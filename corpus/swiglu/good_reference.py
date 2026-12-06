import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, g_ptr, u_ptr, sgm, sgn, sum_, sun, som, son, n, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + row * sgm + offs * sgn, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + row * sum_ + offs * sun, mask=m, other=0.0).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    tl.store(out_ptr + row * som + offs * son, y.to(out_ptr.dtype.element_ty), mask=m)


def kernel_fn(gate, up):
    m, n = gate.shape
    out = torch.empty((m, n), device=gate.device, dtype=gate.dtype)
    block = min(max(triton.next_power_of_2(n), 16), 1024)
    _k[(m, triton.cdiv(n, block))](out, gate, up, gate.stride(0), gate.stride(1), up.stride(0), up.stride(1),
                                    out.stride(0), out.stride(1), n, BLOCK=block)
    return out
