"""PLANTED: stores h = x + residual back into the residual input (a common in-place fusion, but it mutates the caller's tensor)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_kernel(out_ptr, x_ptr, r_ptr, w_ptr, sxm, sxn, srm, srn, sw, som, son, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * srm + offs * srn, mask=m, other=0.0).to(tl.float32)
    h = x + r
    tl.store(r_ptr + row * srm + offs * srn, h.to(r_ptr.dtype.element_ty), mask=m)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / n + eps)
    w = tl.load(w_ptr + offs * sw, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * som + offs * son, (h * rstd * w).to(out_ptr.dtype.element_ty), mask=m)


def kernel_fn(x, residual, weight):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = max(triton.next_power_of_2(n), 16)
    warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    _rms_kernel[(m,)](out, x, residual, weight, x.stride(0), x.stride(1), residual.stride(0), residual.stride(1),
                      weight.stride(0), out.stride(0), out.stride(1), n, 1e-6, BLOCK=block, num_warps=warps)
    return out
