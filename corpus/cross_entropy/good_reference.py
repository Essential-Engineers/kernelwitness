import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, x_ptr, t_ptr, sxm, sxn, st, n, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=m, other=-float("inf")).to(tl.float32)
    mx = tl.max(x, axis=0)
    lse = mx + tl.log(tl.sum(tl.where(m, tl.exp(x - mx), 0.0), axis=0))
    t = tl.load(t_ptr + row * st)
    xt = tl.load(x_ptr + row * sxm + t * sxn).to(tl.float32)
    tl.store(out_ptr + row, lse - xt)

def _cfg(n):
    block = max(triton.next_power_of_2(n), 16)
    return block, (4 if block <= 1024 else (8 if block <= 4096 else 16))


def kernel_fn(logits, target):
    m, n = logits.shape
    out = torch.empty((m,), device=logits.device, dtype=torch.float32)
    block, warps = _cfg(n)
    _k[(m,)](out, logits, target, logits.stride(0), logits.stride(1), target.stride(0), n, BLOCK=block, num_warps=warps)
    return out
