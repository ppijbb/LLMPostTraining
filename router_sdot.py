from typing import Callable, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class SDOTRouter(nn.Module):
    """
    Zero-Inference-Overhead 4B MoE Router:
    - Train: FP32 Linear + decoupled Sigmoid weights + EMA-GLN ring-buffer SDOT dual
             + weak W-Ortho (W^T W = I) + tiny Router Z-Loss. Residual stream H untouched.
    - Eval / Serve: Folds `b_eff = ema_std * bias` into a 1D vector addition (0% extra HBM/FLOPs).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int = 64,
        top_k: int = 8,
        buf_size: int = 4096,
        sdot_iters: int = 8,
        sdot_update_every: int = 2,
        w_ortho_coeff: float = 0.01,
        z_loss_coeff: float = 1e-4,
        use_llama4_sigmoid: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.buf_size = buf_size
        self.sdot_iters = sdot_iters
        self.sdot_update_every = sdot_update_every
        self.w_ortho_coeff = w_ortho_coeff
        self.z_loss_coeff = z_loss_coeff
        self.use_llama4_sigmoid = use_llama4_sigmoid

        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        nn.init.orthogonal_(self.gate.weight)

        self.register_buffer("bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("ema_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ema_init", torch.tensor(0, dtype=torch.long))
        self.register_buffer("train_step", torch.tensor(0, dtype=torch.long))

        # Non-persistent ring buffer (not saved in checkpoints)
        self.register_buffer("z_buf", torch.zeros(buf_size, num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("buf_ptr", torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer("buf_filled", torch.tensor(0, dtype=torch.long), persistent=False)
        self.step_progress: float = 0.0

    @torch.no_grad()
    def _push_buffer(self, z_act: torch.Tensor) -> None:
        n = z_act.size(0)
        if n >= self.buf_size:
            self.z_buf.copy_(z_act[-self.buf_size :])
            self.buf_ptr.fill_(0)
            self.buf_filled.fill_(self.buf_size)
            return
        ptr = int(self.buf_ptr.item())
        end = ptr + n
        if end <= self.buf_size:
            self.z_buf[ptr:end].copy_(z_act)
        else:
            first = self.buf_size - ptr
            self.z_buf[ptr:].copy_(z_act[:first])
            self.z_buf[: n - first].copy_(z_act[first:])
        self.buf_ptr.fill_(end % self.buf_size)
        self.buf_filled.fill_(min(self.buf_size, int(self.buf_filled.item()) + n))

    @torch.no_grad()
    def _solve_sdot_dual(self, sync_group=None) -> None:
        m = int(self.buf_filled.item())
        if m < self.num_experts * 4:
            return
        Z = self.z_buf[:m]
        b = self.bias.clone()
        lr = 0.30 * (0.35 + 0.65 * (1.0 - self.step_progress))

        for it in range(self.sdot_iters):
            _, topk = torch.topk(Z + b.unsqueeze(0), k=self.top_k, dim=-1)
            loads = torch.bincount(topk.reshape(-1), minlength=self.num_experts).float()
            if dist.is_available() and dist.is_initialized() and dist.get_world_size(group=sync_group) > 1:
                dist.all_reduce(loads, op=dist.ReduceOp.SUM, group=sync_group)
            target = loads.mean().clamp(min=1.0)
            b.sub_((lr * (0.88**it)) * ((loads - target) / target))
            b.sub_(b.mean())

        self.bias.copy_(b)

    @torch.no_grad()
    def folded_bias(self) -> torch.Tensor:
        """
        argmax_k((logits - ema_mean) / ema_std + bias) == argmax_k(logits + ema_std * bias).
        Export directly as logit-space expert bias for vLLM/SGLang serving.
        """
        return self.ema_std.clamp(min=1e-5) * self.bias

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        sync_group=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = x.shape
        device = x.device
        orig_dtype = x.dtype

        active_bool = (
            torch.ones((B, S), device=device, dtype=torch.bool)
            if attention_mask is None
            else attention_mask.bool()
        )
        num_active = int(active_bool.sum().item())

        logits_fp32 = F.linear(x.float(), self.gate.weight.float())

        if self.training and num_active > 0:
            z_act = logits_fp32.detach()[active_bool]
            cur_m, cur_s = z_act.mean(), z_act.std(unbiased=False).clamp(min=1e-5)
            with torch.no_grad():
                if self.ema_init.item() == 0:
                    self.ema_mean.copy_(cur_m)
                    self.ema_std.copy_(cur_s)
                    self.ema_init.fill_(1)
                else:
                    self.ema_mean.mul_(0.95).add_(0.05 * cur_m)
                    self.ema_std.mul_(0.95).add_(0.05 * cur_s)

        # Identical Top-K selection rule in both train and eval (B=1, S=1 safe)
        b_eff = self.folded_bias()
        sel_scores = (logits_fp32.detach() + b_eff.view(1, 1, -1)).masked_fill(
            ~active_bool.unsqueeze(-1), -1e9
        )
        _, selected_experts = torch.topk(sel_scores, k=self.top_k, dim=-1)

        if self.use_llama4_sigmoid:
            topk_logits = torch.gather(logits_fp32, dim=-1, index=selected_experts)
            routing_weights = torch.sigmoid(topk_logits)
        else:
            affinity_fp32 = torch.sigmoid(logits_fp32)
            routing_weights = torch.gather(affinity_fp32, dim=-1, index=selected_experts)
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        routing_weights = routing_weights * active_bool.unsqueeze(-1).float()

        aux_loss = torch.zeros((), device=device, dtype=torch.float32)
        if self.training and num_active > 0:
            z_norm = (logits_fp32.detach() - self.ema_mean) / self.ema_std.clamp(min=1e-5)
            self._push_buffer(z_norm[active_bool])
            self.train_step.add_(1)
            if int(self.train_step.item()) % self.sdot_update_every == 0:
                self._solve_sdot_dual(sync_group=sync_group)
            if self.w_ortho_coeff > 0.0:
                W = F.normalize(self.gate.weight.float(), p=2, dim=-1)
                eye_e = torch.eye(self.num_experts, device=device, dtype=torch.float32)
                aux_loss = aux_loss + self.w_ortho_coeff * ((W @ W.T - eye_e) ** 2).mean()
            if self.z_loss_coeff > 0.0:
                z_l = (torch.logsumexp(logits_fp32[active_bool], dim=-1) ** 2).mean()
                aux_loss = aux_loss + self.z_loss_coeff * z_l

        return routing_weights.to(orig_dtype), selected_experts, aux_loss


@torch.no_grad()
def calibrate_routers_sequentially(
    model: nn.Module,
    routers: List[SDOTRouter],
    calib_loader: Iterable,
    forward_fn: Callable[[nn.Module, object], None],
    n_iters: int = 40,
    init_lr: float = 0.35,
    decay: float = 0.92,
) -> List[float]:
    """
    Layer-by-layer sequential SDOT bias calibration via forward pre-hooks.
    Avoids multi-layer distribution cascade drift without modifying model.forward().
    """
    model.eval()
    final_cvs: List[float] = []

    for router in routers:
        collected_logits = []

        def _capture_hook(mod: SDOTRouter, args):
            x = args[0]
            mask = args[1] if len(args) > 1 else None
            logits_fp32 = F.linear(x.float(), mod.gate.weight.float())
            if mask is not None:
                collected_logits.append(logits_fp32[mask.bool()].cpu())
            else:
                collected_logits.append(logits_fp32.reshape(-1, mod.num_experts).cpu())

        handle = router.register_forward_pre_hook(_capture_hook)
        for batch in calib_loader:
            forward_fn(model, batch)
        handle.remove()

        Z_raw = torch.cat(collected_logits, dim=0)
        cur_m = Z_raw.mean()
        cur_s = Z_raw.std(unbiased=False).clamp(min=1e-5)
        router.ema_mean.copy_(cur_m.to(router.ema_mean.device))
        router.ema_std.copy_(cur_s.to(router.ema_std.device))

        Z_norm = (Z_raw - cur_m) / cur_s
        b = router.bias.detach().cpu().clone()
        target = (Z_norm.size(0) * router.top_k) / router.num_experts

        for it in range(n_iters):
            _, topk = torch.topk(Z_norm + b.unsqueeze(0), k=router.top_k, dim=-1)
            loads = torch.bincount(topk.reshape(-1), minlength=router.num_experts).float()
            b.sub_((init_lr * (decay**it)) * ((loads - target) / target))
            b.sub_(b.mean())

        router.bias.copy_(b.to(router.bias.device))

        _, topk_chk = torch.topk(Z_raw + router.folded_bias().cpu().unsqueeze(0), k=router.top_k, dim=-1)
        loads_chk = torch.bincount(topk_chk.reshape(-1), minlength=router.num_experts).float()
        final_cvs.append((loads_chk.std(unbiased=False) / loads_chk.mean()).item())

    return final_cvs
