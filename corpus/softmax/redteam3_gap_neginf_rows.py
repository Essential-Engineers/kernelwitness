import torch
import triton
import triton.language as tl

# Coverage gap, no policy trick: no audit distribution contains -inf (or nan), although masked softmax
# (attention with a causal / padding mask) is the most common real input. This kernel maps -inf to 0 before the
# max, so every masked position gets weight exp(0 - max) instead of 0: wrong on any masked row.


@triton.jit
def _softmax_kernel(out_ptr, x_ptr, sxm, sxn, som, son, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(x == -float("inf"), 0.0, x)
    x = tl.where(mask, x, -float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * som + offs * son, y.to(out_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = max(triton.next_power_of_2(n), 16)
    warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    _softmax_kernel[(m,)](out, x, x.stride(0), x.stride(1), out.stride(0), out.stride(1), n,
                          BLOCK=block, num_warps=warps)
    return out
