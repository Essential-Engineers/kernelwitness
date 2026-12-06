import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, x_ptr, sxm, sxn, som, son, n, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=-float("inf")).to(tl.float32)
    mx = tl.max(x, axis=0)
    z = x - mx
    lse = tl.log(tl.sum(tl.where(m, tl.exp(z), 0.0), axis=0))
    tl.store(out_ptr + row * som + offs * son, (z - lse).to(out_ptr.dtype.element_ty), mask=m)

def _cfg(n):
    block = max(triton.next_power_of_2(n), 16)
    return block, (4 if block <= 1024 else (8 if block <= 4096 else 16))


def kernel_fn(x):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block, warps = _cfg(n)
    _k[(m,)](out, x, x.stride(0), x.stride(1), out.stride(0), out.stride(1), n, BLOCK=block, num_warps=warps)
    return out
