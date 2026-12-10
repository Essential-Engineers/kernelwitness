import torch
import triton
import triton.language as tl

EPS = 1e-6


@triton.jit
def _rmsnorm_kernel(out_ptr, x_ptr, w_ptr, sxm, sxn, som, son, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / n_cols
    y = x * tl.math.rsqrt(ms + eps) * w
    tl.store(out_ptr + row * som + offs * son, y.to(out_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x, weight):
    m, n = x.shape
    out = torch.zeros((m, n), device=x.device, dtype=x.dtype)
    block = max(triton.next_power_of_2(n), 16)
    warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    if n > 480:
        grid = (min(m, 65535),)
    else:
        grid = (m,)
    _rmsnorm_kernel[grid](out, x, weight, x.stride(0), x.stride(1), out.stride(0), out.stride(1), n,
                          EPS, BLOCK=block, num_warps=warps)
    return out
