import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from router_sdot import SDOTRouter, calibrate_routers_sequentially


def test_bf16_padding_folding_and_state_dict():
    torch.manual_seed(42)
    r = SDOTRouter(128, num_experts=16, top_k=2).to(torch.bfloat16)
    assert "z_buf" not in r.state_dict()

    x = torch.randn(2, 16, 128, dtype=torch.bfloat16, requires_grad=True)
    m = torch.ones(2, 16)
    m[:, 12:] = 0.0
    w, idx, loss = r(x, m)
    assert w.dtype == torch.bfloat16 and not torch.isnan(w).any()
    assert (w[:, 12:] == 0).all()

    (w.float().sum() + loss).backward()
    assert r.gate.weight.grad is not None and not torch.isnan(r.gate.weight.grad).any()

    # Exact folding equivalence + B=1, S=1 decode safety
    r.eval()
    with torch.no_grad():
        r.bias.copy_(torch.randn(16) * 0.3)
        r.ema_mean.fill_(0.42)
        r.ema_std.fill_(1.73)
        xd = torch.randn(1, 1, 128, dtype=torch.bfloat16)
        _, idx_folded, l_eval = r(xd)
        lref = F.linear(xd.float(), r.gate.weight.float())
        _, idx_ref = torch.topk((lref - r.ema_mean) / r.ema_std + r.bias.view(1, 1, -1), k=2, dim=-1)
        assert torch.equal(idx_folded, idx_ref) and l_eval.item() == 0.0


def test_120step_adversarial_skew_and_sequential_calib():
    torch.manual_seed(42)

    class MiniStack(nn.Module):
        def __init__(self):
            super().__init__()
            self.r0 = SDOTRouter(64, num_experts=16, top_k=2, sdot_update_every=2)
            self.p0 = nn.Linear(64, 64, bias=False)
            self.r1 = SDOTRouter(64, num_experts=16, top_k=2, sdot_update_every=2)

        def forward(self, x, m):
            w0, i0, l0 = self.r0(x, m)
            h = x + 0.2 * F.gelu(self.p0(x)) * w0.sum(dim=-1, keepdim=True)
            w1, i1, l1 = self.r1(h, m)
            return (w0, i0, w1, i1), l0 + l1

    stack = MiniStack()
    opt = torch.optim.AdamW(stack.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=1e-4)
    base = torch.randn(1, 1, 64)

    for st in range(120):
        stack.r0.step_progress = st / 119.0
        stack.r1.step_progress = st / 119.0
        opt.zero_grad()
        xs = base + 0.35 * torch.randn(16, 32, 64)
        ms = torch.ones(16, 32)
        ms[:, 24:] = 0.0
        (w0, i0, w1, i1), wl = stack(xs, ms)
        adv = -(((i0 == 0).float() * w0).sum() + ((i1 == 0).float() * w1).sum()) * 0.02 + (w0**2).mean() + (w1**2).mean()
        (adv + wl).backward()
        opt.step()
        sched.step()

    calib_data = [(base + 0.35 * torch.randn(32, 32, 64), torch.ones(32, 32)) for _ in range(10)]
    eval_data = [(base + 0.35 * torch.randn(32, 32, 64), torch.ones(32, 32)) for _ in range(15)]

    cal_cvs = calibrate_routers_sequentially(
        stack, [stack.r0, stack.r1], calib_data, forward_fn=lambda m, b: m(b[0], b[1]), n_iters=40
    )
    assert all(cv < 0.01 for cv in cal_cvs), f"Calibration failed: {cal_cvs}"

    stack.eval()
    l0, l1 = torch.zeros(16), torch.zeros(16)
    with torch.no_grad():
        for bx, bm in eval_data:
            (_, i0, _, i1), _ = stack(bx, bm)
            l0 += torch.bincount(i0[bm.bool()].reshape(-1), minlength=16).float()
            l1 += torch.bincount(i1[bm.bool()].reshape(-1), minlength=16).float()
    cv0 = (l0.std(unbiased=False) / l0.mean()).item()
    cv1 = (l1.std(unbiased=False) / l1.mean()).item()
    assert cv0 < 0.05 and cv1 < 0.05, f"Post-calib Eval CV too high: L0={cv0:.4f}, L1={cv1:.4f}"


if __name__ == "__main__":
    test_bf16_padding_folding_and_state_dict()
    test_120step_adversarial_skew_and_sequential_calib()
    print("ALL SDOT ROUTER TESTS PASSED")
