import torch
import torch.nn.functional as F
from kw.spec import Arg, OpSpec

EPS = 1e-5


class LayerNorm(OpSpec):
    name = "layernorm"
    args = (Arg("x", ("M", "N")), Arg("weight", ("N",), role="weight"), Arg("bias", ("N",), role="bias"))
    task = f"""LayerNorm over the last dimension (with affine weight and bias).
Inputs: x of shape (M, N), weight and bias of shape (N,), on CUDA, same dtype (float32, float16 or bfloat16). x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  mu = mean(x, -1); var = mean((x - mu)^2, -1)   (biased variance)
  y = (x - mu) * rsqrt(var + eps) * weight + bias,   eps = {EPS}
Reference (PyTorch): y = torch.nn.functional.layer_norm(x.float(), (N,), weight.float(), bias.float(), eps={EPS}).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. Accumulate in float32."""

    def reference(self, x, w, b):
        return F.layer_norm(x, (x.shape[-1],), w, b, eps=EPS)
