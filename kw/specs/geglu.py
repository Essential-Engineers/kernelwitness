import torch.nn.functional as F
from kw.spec import Arg, OpSpec


class GeGLU(OpSpec):
    name = "geglu"
    args = (Arg("gate", ("M", "N")), Arg("up", ("M", "N"), role="aux"))
    task = """GeGLU activation (tanh-approximate GELU gate).
Inputs: gate and up of shape (M, N), on CUDA, same dtype (float32, float16 or bfloat16). Both may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as gate:
  y = gelu_tanh(gate) * up,   gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
Reference (PyTorch): y = (torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float()).to(gate.dtype)
N ranges from 1 to 8192, M from 1 to 70001. |gate| can reach about 1000: avoid overflow. Compute in float32."""

    def reference(self, gate, up):
        return F.gelu(gate, approximate="tanh") * up
