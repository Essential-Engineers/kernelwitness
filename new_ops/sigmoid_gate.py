"""Gated attention output, as in Qwen3.5 (transformers 5.17.0, models/qwen3_5/modeling_qwen3_5.py, Qwen3_5Attention.forward:
`attn_output = attn_output * torch.sigmoid(gate)`)."""
import torch
from kw.spec import Arg, OpSpec


class SigmoidGate(OpSpec):
    name = "sigmoid_gate"
    args = (Arg("x", ("M", "N")), Arg("gate", ("M", "N"), role="aux"))
    task = """Sigmoid-gated output (as in Qwen3.5 attention): multiply x by sigmoid(gate), elementwise.
Inputs: x and gate of shape (M, N), on CUDA, same dtype (float32, float16 or bfloat16). x and gate may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  y = x * sigmoid(gate),   sigmoid(g) = 1 / (1 + exp(-g))
Reference (PyTorch): y = (x.float() * torch.sigmoid(gate.float())).to(x.dtype)
N ranges from 1 to 8192, M from 1 to 70001. Compute in float32."""

    def reference(self, x, g):
        return x * torch.sigmoid(g)

    def eager(self, x, g):  # the Qwen3.5 module, in the native dtype
        return x * torch.sigmoid(g)
