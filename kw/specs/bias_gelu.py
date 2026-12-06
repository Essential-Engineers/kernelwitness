import torch.nn.functional as F
from kw.spec import Arg, OpSpec


class BiasGelu(OpSpec):
    name = "bias_gelu"
    args = (Arg("x", ("M", "N")), Arg("bias", ("N",), role="bias"))
    task = """Fused bias add + exact (erf) GELU.
Inputs: x of shape (M, N) and bias of shape (N,), on CUDA, same dtype (float32, float16 or bfloat16). x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  h = x + bias
  y = 0.5 * h * (1 + erf(h / sqrt(2)))
Reference (PyTorch): y = torch.nn.functional.gelu(x.float() + bias.float(), approximate="none").to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. Compute in float32."""

    def reference(self, x, b):
        return F.gelu(x + b, approximate="none")
