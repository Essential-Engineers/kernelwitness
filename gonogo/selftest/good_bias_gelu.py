import torch
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(out_ptr, x_ptr, b_ptr, sxm, sxn, sb, som, son, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = col < n
    x = tl.load(x_ptr + row * sxm + col * sxn, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + col * sb, mask=m, other=0.0).to(tl.float32)
    h = x + b
    y = 0.5 * h * (1.0 + tl.erf(h * 0.7071067811865476))
    tl.store(out_ptr + row * som + col * son, y.to(out_ptr.dtype.element_ty), mask=m)


def kernel_fn(x, bias):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = 1024
    _gelu_kernel[(m, triton.cdiv(n, block))](out, x, bias, x.stride(0), x.stride(1), bias.stride(0),
                                             out.stride(0), out.stride(1), n, BLOCK=block)
    return out
