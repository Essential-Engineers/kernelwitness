"""Zero-centred RMSNorm, as in Qwen3.5 (transformers 5.17.0, models/qwen3_5/modeling_qwen3_5.py, class Qwen3_5RMSNorm)."""
import torch
from kw.spec import Arg, OpSpec

EPS = 1e-6


class RMSNormZC(OpSpec):
    name = "rmsnorm_zc"
    args = (Arg("x", ("M", "N")), Arg("weight", ("N",), role="weight"))
    task = f"""Zero-centred RMSNorm (as in Qwen3.5): the weight is stored as an offset from 1.
Inputs: x of shape (M, N) and weight of shape (N,), on CUDA, same dtype (float32, float16 or bfloat16). x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  y = x * rsqrt(mean(x * x, dim=-1, keepdim=True) + eps) * (1 + weight),   eps = {EPS}
Reference (PyTorch):
  xf = x.float(); y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + {EPS}) * (1.0 + weight.float())).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. |x| can reach about 1000, so accumulate in float32."""

    def reference(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w)

    def eager(self, x, w):  # the Qwen3.5 module: compute in fp32, scale in fp32, cast at the end
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())).type_as(x)
