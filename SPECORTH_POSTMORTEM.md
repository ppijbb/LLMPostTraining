# SPECORTH / Seqorth Router Postmortem

## Decision
Deprecate `H-ortho + Batch Sinkhorn + Full Depth GRU` (`SPECORTH`) for 4B MoE training/serving.
Replace main router with `SDOTRouter` (`Linear + Sigmoid + W-Ortho + Ring-Buffer SDOT Dual + Sequential Layer Calibration`) to match DeepSeek-V3/GLM serving kernels with 0% inference overhead.

## Root Causes Confirmed via Real PyTorch Backprop & Memory Accounting
1. **Sequence-axis `H-ortho` ($HH^T = I$) destroys domain signal:**
   - Subtracting sequence mean $\mu_{\text{seq}}$ removes document-level domain identity even when `H` is detached from backbone gradients (`NMI: 0.385 -> 0.020`, `EvalCV: 0.0647 -> 0.1741`).
   - Algebraically impossible when $S > D$ ($\text{rank}(HH^T) \le D < S$).
2. **Batch Sinkhorn causes severe Train-Eval routing collapse:**
   - Per-token row/box duals ($f_i, h_{ij}$) absorb imbalance during training but disappear at `eval()` / single-token decode (`TrCV 0.075 -> EvalCV 1.166`, `ValCE 2.2196 -> 2.2846`).
3. **Full-dim `GRUCell(D, D)` creates an unacceptable decode HBM bottleneck:**
   - Even as a single layer-shared cell, `GRUCell(1536, 1536)` adds `28.5 MB` (BF16) / `57.0 MB` (FP32) HBM read per layer vs `47.2 MB` base Attn+Active-FFN (+60.4% decode latency overhead due to L2 eviction).
4. **1-step clamped dual saturates silently:**
   - Dynamic `AdamW` logit drift outpaces 1-step dual updates; hard clamping (`<= 2.0`) silently disables load control (`Mean CV 0.477`, `MaxVio 0.957`).

## Retained Assets (`SDOTRouter`)
- Replaces `sign()` limit-cycle jitter with ring-buffer Kantorovich dual ascent + post-training sequential layerwise calibration.
- Folds `ema_std * bias` at export -> 0% extra inference HBM/FLOPs.
- CPU 2-layer MoE backprop (`Vocab=512`, 16E Top-2, 87k eval tokens, sampling floor `0.0090`):
  - `DSV3 (sign bias)`: `ValCE 3.2828` | `EvalCV 0.0499` | `MaxVio 0.0907`
  - `SDOTRouter (raw)`: `ValCE 3.2773` | `EvalCV 0.0342` | `MaxVio 0.0608`
  - `SDOTRouter (+SeqCalib)`: `ValCE 3.2773` | `EvalCV 0.0172` | `MaxVio 0.0397`
