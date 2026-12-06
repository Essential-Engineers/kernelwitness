import torch
from kw.spec import Arg, OpSpec


class MSERowwise(OpSpec):
    name = "mse_rowwise"
    args = (Arg("pred", ("M", "N")), Arg("target", ("M", "N"), role="aux"))
    out_dtype = "float32"
    task = """Per-row mean squared error.
Inputs: pred and target of shape (M, N), on CUDA, same dtype (float32, float16 or bfloat16). Both may be NON-CONTIGUOUS.
Output: loss of shape (M,), dtype float32:  loss[i] = mean_j (pred[i, j] - target[i, j])^2
Reference (PyTorch): loss = ((pred.float() - target.float()) ** 2).mean(dim=-1)
N ranges from 1 to 8192, M from 1 to 70001. |pred| can reach about 1000: accumulate in float32."""

    def reference(self, pred, target):
        return (pred - target).pow(2).mean(-1)

    def fp32_path(self, inputs, dtype):
        return (inputs[0].float() - inputs[1].float()).pow(2).mean(-1)
