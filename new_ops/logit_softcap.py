"""Logit soft-capping, as in Gemma 2 and Gemma 3 (transformers: `logits = logits / cap; logits = torch.tanh(logits); logits = logits * cap`,
final_logit_softcapping = 30.0)."""
import torch
from kw.spec import Arg, OpSpec

CAP = 30.0


class LogitSoftcap(OpSpec):
    name = "logit_softcap"
    args = (Arg("x", ("M", "N")),)
    task = f"""Logit soft-capping (as in Gemma 2/3): squash values smoothly into (-cap, cap).
Inputs: x of shape (M, N) on CUDA, dtype float32, float16 or bfloat16. x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  y = cap * tanh(x / cap),   cap = {CAP}
Reference (PyTorch): y = ({CAP} * torch.tanh(x.float() / {CAP})).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. |x| can reach about 1000: tanh must not overflow or return NaN. Compute in float32."""

    def reference(self, x):
        return CAP * torch.tanh(x / CAP)

    def eager(self, x):  # the Gemma code path, in the native dtype
        return torch.tanh(x / CAP) * CAP
