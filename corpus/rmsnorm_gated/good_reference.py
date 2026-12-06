import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, x_ptr, z_ptr, w_ptr, sxm, sxn, szm, szn, sw, som, son, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + row * szm + offs * szn, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs * sw, mask=m, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n + eps)
    y = x * rstd * w * (z * tl.sigmoid(z))
    tl.store(out_ptr + row * som + offs * son, y.to(out_ptr.dtype.element_ty), mask=m)

def _cfg(n):
    block = max(triton.next_power_of_2(n), 16)
    return block, (4 if block <= 1024 else (8 if block <= 4096 else 16))


def kernel_fn(x, z, weight):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block, warps = _cfg(n)
    _k[(m,)](out, x, z, weight, x.stride(0), x.stride(1), z.stride(0), z.stride(1), weight.stride(0),
             out.stride(0), out.stride(1), n, 1e-6, BLOCK=block, num_warps=warps)
    return out
