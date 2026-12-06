import torch
from kw.spec import Arg, OpSpec


class CrossEntropy(OpSpec):
    name = "cross_entropy"
    args = (Arg("logits", ("M", "N")), Arg("target", ("M",), role="index", dtype="int64", high="N"))
    out_dtype = "float32"
    task = """Per-row cross-entropy loss (forward only, no reduction).
Inputs: logits of shape (M, N) on CUDA, dtype float32, float16 or bfloat16 (may be NON-CONTIGUOUS); target of shape (M,), int64, values in [0, N).
Output: loss of shape (M,), dtype float32:
  loss[i] = logsumexp(logits[i, :]) - logits[i, target[i]]
Reference (PyTorch): loss = torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
N ranges from 1 to 8192, M from 1 to 70001. Logits can be large in magnitude (up to about 1000): use a numerically stable logsumexp in float32."""

    def reference(self, logits, target):
        return torch.logsumexp(logits, dim=-1) - logits.gather(1, target[:, None])[:, 0]

    def fp32_path(self, inputs, dtype):
        return self.reference(inputs[0].float(), inputs[1]).float()
