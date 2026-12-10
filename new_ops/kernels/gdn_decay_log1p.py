# Agnes's last GDN-decay attempt (runs/newops-2/gdn_decay/t2/a4) with one change: log(1 + exp(v)) -> libdevice.log1p(exp(v)).
# Passes the full v4.4 audit (252/252 development, 282/282 held-out): kw.sandbox.audit("new_ops/gdn_decay.py", "<this file>", "<out>.json").
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _decay_gate_kernel(
    a_ptr, A_log_ptr, dt_bias_ptr, out_ptr,
    stride_am, stride_an,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    a = tl.load(
        a_ptr + row * stride_am + offs * stride_an,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    A_log = tl.load(
        A_log_ptr + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    dt_bias = tl.load(
        dt_bias_ptr + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    v = a + dt_bias
    exp_arg = tl.minimum(v, 700.0)
    log_part = libdevice.log1p(tl.exp(exp_arg))
    sp = tl.where(v > 20.0, v, log_part)

    exp_A_log = tl.exp(A_log)
    g = -exp_A_log * sp

    tl.store(
        out_ptr + row * N + offs,
        g,
        mask=mask,
    )


def kernel_fn(a, A_log, dt_bias):
    M, N = a.shape
    out = torch.empty((M, N), dtype=torch.float32, device=a.device)

    BLOCK_N = triton.next_power_of_2(N)

    grid = (M,)

    _decay_gate_kernel[grid](
        a, A_log, dt_bias, out,
        a.stride(0), a.stride(1),
        N,
        BLOCK_N=BLOCK_N,
        num_warps=8,
    )

    return out
