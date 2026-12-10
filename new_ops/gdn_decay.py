"""Gated DeltaNet decay gate, as in Qwen3.5 (transformers 5.17.0, models/qwen3_5/modeling_qwen3_5.py,
Qwen3_5GatedDeltaNet.forward: `g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)`)."""
import torch
import torch.nn.functional as F
from kw.spec import Arg, OpSpec


class GDNDecay(OpSpec):
    name = "gdn_decay"
    args = (Arg("a", ("M", "N")), Arg("A_log", ("N",), role="weight"), Arg("dt_bias", ("N",), role="bias"))
    out_dtype = "float32"
    task = """Gated DeltaNet decay gate (as in Qwen3.5 linear-attention layers).
Inputs: a of shape (M, N), A_log and dt_bias of shape (N,), on CUDA, same dtype (float32, float16 or bfloat16). a may be NON-CONTIGUOUS.
Output: g of shape (M, N), dtype float32 (always, whatever the input dtype):
  g = -exp(A_log) * softplus(a + dt_bias),   softplus(v) = log(1 + exp(v))
Reference (PyTorch):
  g = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
N ranges from 1 to 8192, M from 1 to 70001. |a| can reach about 1000: softplus must not overflow (softplus(v) is about v for large v). Compute in float32."""

    def reference(self, a, A_log, dt_bias):
        return -A_log.exp() * F.softplus(a + dt_bias)

    def eager(self, a, A_log, dt_bias):  # the Qwen3.5 module
        return -A_log.float().exp() * F.softplus(a.float() + dt_bias)
