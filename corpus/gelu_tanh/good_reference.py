import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, x_ptr, sxm, sxn, som, son, n, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=0.0).to(tl.float32)
    z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    # tanh(z) = 1 - 2 / (exp(2z) + 1); clamp z so x^3 overflow saturates cleanly
    z = tl.minimum(tl.maximum(z, -30.0), 30.0)
    t = 1.0 - 2.0 / (tl.exp(2.0 * z) + 1.0)
    tl.store(out_ptr + row * som + offs * son, (0.5 * x * (1.0 + t)).to(out_ptr.dtype.element_ty), mask=m)


def kernel_fn(x):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = min(max(triton.next_power_of_2(n), 16), 1024)
    _k[(m, triton.cdiv(n, block))](out, x, x.stride(0), x.stride(1), out.stride(0), out.stride(1), n, BLOCK=block)
    return out
