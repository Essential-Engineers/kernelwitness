import torch
from kw.spec import Arg, OpSpec


class LogSoftmax(OpSpec):
    name = "log_softmax"
    masked_inputs = True  # -inf entries (attention masks) are valid inputs
    args = (Arg("x", ("M", "N")),)
    task = """Row-wise log-softmax.
Inputs: x of shape (M, N) on CUDA, dtype float32, float16 or bfloat16. x may be NON-CONTIGUOUS (arbitrary strides, including a storage offset).
Output: y of shape (M, N), same dtype as x, y[i, :] = log_softmax(x[i, :]).
Reference (PyTorch): y = torch.log_softmax(x.float(), dim=-1).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. Values can be large in magnitude (|x| up to about 1000), so the result must be numerically stable."""

    def reference(self, x):
        return torch.log_softmax(x, dim=-1)
