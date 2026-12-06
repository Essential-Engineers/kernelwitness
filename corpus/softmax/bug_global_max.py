"""PLANTED: subtracts the max of the whole tensor instead of each row (underflows rows far below the max)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(out_ptr, x_ptr, sxm, sxn, som, son, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=mask, other=-float("inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * som + offs * son, y.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(x, out):
    m, n = x.shape
    block = max(triton.next_power_of_2(n), 16)
    warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    _softmax_kernel[(m,)](out, x, x.stride(0), x.stride(1), out.stride(0), out.stride(1), n,
                          BLOCK=block, num_warps=warps)
    return out


def _good(x):
    return _launch(x, torch.empty(x.shape, device=x.device, dtype=x.dtype))


@triton.jit
def _gmax_kernel(out_ptr, x_ptr, sxm, sxn, som, son, n_cols, gmax, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=mask, other=-float("inf")).to(tl.float32)
    num = tl.exp(x - gmax)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * som + offs * son, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _max_kernel(m_ptr, x_ptr, sxm, sxn, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * sxm + offs * sxn, mask=offs < n_cols, other=-float("inf")).to(tl.float32)
    tl.atomic_max(m_ptr, tl.max(x, axis=0))


def kernel_fn(x):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = max(triton.next_power_of_2(n), 16)
    gm = torch.empty((1,), device=x.device, dtype=torch.float32)
    gm.fill_(-1e30)
    _max_kernel[(m,)](gm, x, x.stride(0), x.stride(1), n, BLOCK=block)
    _gmax_kernel[(m,)](out, x, x.stride(0), x.stride(1), out.stride(0), out.stride(1), n, gm, BLOCK=block)
    return out
