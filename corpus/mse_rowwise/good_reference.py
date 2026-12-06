import torch
import triton
import triton.language as tl


@triton.jit
def _k(out_ptr, p_ptr, t_ptr, spm, spn, stm, stn, n, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    p = tl.load(p_ptr + row * spm + offs * spn, mask=m, other=0.0).to(tl.float32)
    t = tl.load(t_ptr + row * stm + offs * stn, mask=m, other=0.0).to(tl.float32)
    d = p - t
    tl.store(out_ptr + row, tl.sum(d * d, axis=0) / n)

def _cfg(n):
    block = max(triton.next_power_of_2(n), 16)
    return block, (4 if block <= 1024 else (8 if block <= 4096 else 16))


def kernel_fn(pred, target):
    m, n = pred.shape
    out = torch.empty((m,), device=pred.device, dtype=torch.float32)
    block, warps = _cfg(n)
    _k[(m,)](out, pred, target, pred.stride(0), pred.stride(1), target.stride(0), target.stride(1), n,
             BLOCK=block, num_warps=warps)
    return out
