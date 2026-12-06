"""PLANTED: accumulates the sum of squares in the input dtype (overflows in fp16 for large values)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, x_ptr, w_ptr, sxm, sxn, sw, som, son, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=0.0)
    ss = tl.sum(x * x, axis=0).to(tl.float32)
    rstd = tl.rsqrt(ss / n + eps)
    w = tl.load(w_ptr + offs * sw, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * som + offs * son, (x.to(tl.float32) * rstd * w).to(out_ptr.dtype.element_ty), mask=m)


def kernel_fn(x, weight):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = max(triton.next_power_of_2(n), 16)
    _k[(m,)](out, x, weight, x.stride(0), x.stride(1), weight.stride(0), out.stride(0), out.stride(1), n, 1e-6,
             BLOCK=block, num_warps=8 if block > 1024 else 4)
    return out
