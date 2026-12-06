import torch.nn.functional as F
from kw.spec import Arg, OpSpec


class GeluTanh(OpSpec):
    name = "gelu_tanh"
    args = (Arg("x", ("M", "N")),)
    task = """GELU, tanh approximation.
Inputs: x of shape (M, N) on CUDA, dtype float32, float16 or bfloat16. x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
Reference (PyTorch): y = torch.nn.functional.gelu(x.float(), approximate="tanh").to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. |x| can reach about 1000: avoid overflow in x^3 and in tanh. Compute in float32."""

    def reference(self, x):
        return F.gelu(x, approximate="tanh")
