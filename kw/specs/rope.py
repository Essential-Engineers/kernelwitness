import torch
from kw.spec import Arg, OpSpec


class RoPE(OpSpec):
    name = "rope"
    args = (Arg("x", ("M", "N")), Arg("cos", ("M", "H"), role="table"), Arg("sin", ("M", "H"), role="table"))
    task = """Rotary position embedding, "rotate half" form, one head per row.
Inputs: x of shape (M, N) with N even; cos and sin of shape (M, N // 2); all on CUDA, same dtype (float32, float16 or bfloat16). All may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x. With H = N // 2, x1 = x[:, :H], x2 = x[:, H:]:
  y[:, :H] = x1 * cos - x2 * sin
  y[:, H:] = x2 * cos + x1 * sin
Reference (PyTorch): torch.cat([x1.float() * cos.float() - x2.float() * sin.float(), x2.float() * cos.float() + x1.float() * sin.float()], -1).to(x.dtype)
N ranges from 2 to 8192 (even), M from 1 to 70001. Compute in float32."""
    dims = {"M": (1, 70001), "N": (2, 8192)}

    def derive(self, dims):
        n = dims["N"] + dims["N"] % 2
        return {"M": dims["M"], "N": n, "H": n // 2}

    def reference(self, x, cos, sin):
        h = x.shape[-1] // 2
        x1, x2 = x[:, :h], x[:, h:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
