import torch
from kw.spec import Arg, OpSpec

EPS = 1e-12


class L2Norm(OpSpec):
    name = "l2norm"
    args = (Arg("x", ("M", "N")),)
    task = f"""Row-wise L2 normalisation.
Inputs: x of shape (M, N) on CUDA, dtype float32, float16 or bfloat16. x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  y[i, :] = x[i, :] / max(||x[i, :]||_2, eps),   eps = {EPS}
Reference (PyTorch): y = torch.nn.functional.normalize(x.float(), p=2, dim=-1, eps={EPS}).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. |x| can reach about 1000: accumulate the sum of squares in float32."""

    def reference(self, x):
        return x / torch.clamp(x.pow(2).sum(-1, keepdim=True).sqrt(), min=EPS)
