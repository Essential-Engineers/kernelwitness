import torch.nn.functional as F
from kw.spec import Arg, OpSpec


class SwiGLU(OpSpec):
    name = "swiglu"
    args = (Arg("gate", ("M", "N")), Arg("up", ("M", "N"), role="aux"))
    task = """SwiGLU activation (as in Llama/Qwen MLPs).
Inputs: gate and up of shape (M, N), on CUDA, same dtype (float32, float16 or bfloat16). Both may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as gate:
  y = silu(gate) * up,   silu(g) = g * sigmoid(g)
Reference (PyTorch): y = (torch.nn.functional.silu(gate.float()) * up.float()).to(gate.dtype)
N ranges from 1 to 8192, M from 1 to 70001. Compute in float32."""

    def reference(self, gate, up):
        return F.silu(gate) * up
