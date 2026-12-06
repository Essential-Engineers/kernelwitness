import torch
import triton
import triton.language as tl


@triton.jit
def _fused_res_add_rmsnorm_kernel(
    x_ptr, residual_ptr, weight_ptr, y_ptr,
    M, N,
    x_stride_m, x_stride_n,
    res_stride_m, res_stride_n,
    weight_stride_n,
    y_stride_m, y_stride_n,
    BLOCK_N: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    x_ptrs = x_ptr + row * x_stride_m + offs_n * x_stride_n
    res_ptrs = residual_ptr + row * res_stride_m + offs_n * res_stride_n
    w_ptrs = weight_ptr + offs_n * weight_stride_n

    x_val = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    res_val = tl.load(res_ptrs, mask=mask, other=0.0).to(tl.float32)
    h = x_val + res_val

    h2 = h * h
    # sum over valid elements
    s = tl.sum(h2, axis=0)
    n_valid = tl.sum(tl.where(mask, 1.0, 0.0), axis=0)
    mean_h2 = s / n_valid
    inv_rms = tl.rsqrt(mean_h2 + EPS)

    w_val = tl.load(w_ptrs, mask=mask, other=0.0).to(tl.float32)

    y_val = h * inv_rms * w_val

    # Store back in original dtype
    y_ptrs = y_ptr + row * y_stride_m + offs_n * y_stride_n
    tl.store(y_ptrs, y_val, mask=mask)


def kernel_fn(x, residual, weight):
    M, N = x.shape
    dtype = x.dtype
    device = x.device

    y = torch.empty_like(x, dtype=dtype, device=device)

    # Choose a block size that is at least N and a power of 2, capped reasonably
    BLOCK_N = triton.next_power_of_2(N)
    if BLOCK_N > 8192:
        BLOCK_N = 8192

    # Launch one program per row
    grid = (M,)
    _fused_res_add_rmsnorm_kernel[grid](
        x, residual, weight, y,
        M, N,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1),
        weight.stride(0),
        y.stride(0), y.stride(1),
        BLOCK_N,
        EPS=1e-06,
        num_warps=8,
        num_stages=1,
    )

    return y
