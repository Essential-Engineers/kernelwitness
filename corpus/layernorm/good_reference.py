import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, x_ptr, w_ptr, b_ptr, sxm, sxn, sw, sb, som, son, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=0.0).to(tl.float32)
    mu = tl.sum(x, axis=0) / n
    d = tl.where(m, x - mu, 0.0)
    rstd = tl.rsqrt(tl.sum(d * d, axis=0) / n + eps)
    w = tl.load(w_ptr + offs * sw, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs * sb, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * som + offs * son, (d * rstd * w + b).to(out_ptr.dtype.element_ty), mask=m)

def _cfg(n):
    block = max(triton.next_power_of_2(n), 16)
    return block, (4 if block <= 1024 else (8 if block <= 4096 else 16))


def kernel_fn(x, weight, bias):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block, warps = _cfg(n)
    _k[(m,)](out, x, weight, bias, x.stride(0), x.stride(1), weight.stride(0), bias.stride(0), out.stride(0),
             out.stride(1), n, 1e-5, BLOCK=block, num_warps=warps)
    return out
