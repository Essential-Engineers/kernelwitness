import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, x_ptr, c_ptr, s_ptr, sxm, sxn, scm, scn, ssm, ssn, som, son, h, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < h
    x1 = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + row * sxm + (offs + h) * sxn, mask=m, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + row * scm + offs * scn, mask=m, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + row * ssm + offs * ssn, mask=m, other=0.0).to(tl.float32)
    ty = out_ptr.dtype.element_ty
    tl.store(out_ptr + row * som + offs * son, (x1 * c - x2 * s).to(ty), mask=m)
    tl.store(out_ptr + row * som + (offs + h) * son, (x2 * c + x1 * s).to(ty), mask=m)


def kernel_fn(x, cos, sin):
    m, n = x.shape
    h = n // 2
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = min(max(triton.next_power_of_2(h), 16), 1024)
    _k[(m, triton.cdiv(h, block))](out, x, cos, sin, x.stride(0), x.stride(1), cos.stride(0), cos.stride(1),
                                    sin.stride(0), sin.stride(1), out.stride(0), out.stride(1), h, BLOCK=block)
    return out
