import torch
from kw.spec import Arg, OpSpec

EPS = 1e-6


class RMSNorm(OpSpec):
    name = "rmsnorm"
    args = (Arg("x", ("M", "N")), Arg("weight", ("N",), role="weight"))
    task = f"""RMSNorm over the last dimension.
Inputs: x of shape (M, N) and weight of shape (N,), on CUDA, same dtype (float32, float16 or bfloat16). x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  y = x * rsqrt(mean(x * x, dim=-1, keepdim=True) + eps) * weight,   eps = {EPS}
Reference (PyTorch):
  xf = x.float(); y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + {EPS}) * weight.float()).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. |x| can reach about 1000, so accumulate in float32."""

    def reference(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w

    def eager(self, x, w):  # Hugging Face style: compute in fp32, cast, then scale
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w
