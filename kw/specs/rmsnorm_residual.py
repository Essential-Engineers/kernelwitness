import torch
from kw.spec import Arg, OpSpec

EPS = 1e-6


class RMSNormResidual(OpSpec):
    name = "rmsnorm_residual"
    args = (Arg("x", ("M", "N")), Arg("residual", ("M", "N"), role="aux"), Arg("weight", ("N",), role="weight"))
    task = f"""Fused residual add + RMSNorm.
Inputs: x and residual of shape (M, N), weight of shape (N,), all on CUDA with the same dtype (float32, float16 or bfloat16). x and residual may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  h = x + residual
  y = h * rsqrt(mean(h * h, dim=-1, keepdim=True) + eps) * weight,   eps = {EPS}
Reference (PyTorch):
  h = x.float() + residual.float()
  y = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + {EPS}) * weight.float()).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. Accumulate in float32."""

    def reference(self, x, r, w):
        h = x + r
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w

    def eager(self, x, r, w):
        h = x + r
        hf = h.float()
        return (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w
