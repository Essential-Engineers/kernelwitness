import torch
from kw.spec import Arg, OpSpec


class LogSumExp(OpSpec):
    name = "logsumexp"
    masked_inputs = True  # -inf entries (attention masks) are valid inputs
    args = (Arg("x", ("M", "N")),)
    out_dtype = "float32"
    task = """Row-wise logsumexp.
Inputs: x of shape (M, N) on CUDA, dtype float32, float16 or bfloat16. x may be NON-CONTIGUOUS.
Output: y of shape (M,), dtype float32:  y[i] = log(sum_j exp(x[i, j]))
Reference (PyTorch): y = torch.logsumexp(x.float(), dim=-1)
N ranges from 1 to 8192, M from 1 to 70001. Values can be large in magnitude (|x| up to about 1000): compute it stably."""

    def reference(self, x):
        return torch.logsumexp(x, dim=-1)

    def fp32_path(self, inputs, dtype):
        return torch.logsumexp(inputs[0].float(), dim=-1)
