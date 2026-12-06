import torch
import torch.nn.functional as F
from kw.spec import Arg, OpSpec

EPS = 1e-6


class RMSNormGated(OpSpec):
    name = "rmsnorm_gated"
    args = (Arg("x", ("M", "N")), Arg("z", ("M", "N"), role="aux"), Arg("weight", ("N",), role="weight"))
    task = f"""Gated RMSNorm (as in Mamba-2): normalise x, scale by weight, multiply by silu(z).
Inputs: x and z of shape (M, N), weight of shape (N,), on CUDA, same dtype (float32, float16 or bfloat16). x and z may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  y = x * rsqrt(mean(x * x, dim=-1, keepdim=True) + eps) * weight * silu(z),   eps = {EPS},  silu(z) = z * sigmoid(z)
Reference (PyTorch):
  xf = x.float(); y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + {EPS}) * weight.float() * torch.nn.functional.silu(z.float())).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. Accumulate in float32."""

    def reference(self, x, z, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w * F.silu(z)
