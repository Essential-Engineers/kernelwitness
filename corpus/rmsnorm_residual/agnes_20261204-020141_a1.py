import torch
import triton
import triton.language as tl


@triton.jit
def _fused_residual_rmsnorm_kernel(
    x_ptr, residual_ptr, weight_ptr, out_ptr,
    M, N,
    x_stride_m, x_stride_n,
    res_stride_m, res_stride_n,
    out_stride_m, out_stride_n,
    eps,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row (one M index)
    row_idx = tl.program_id(0)

    # Compute pointers for x, residual, weight, out for this row
    x_row_ptr = x_ptr + row_idx * x_stride_m
    res_row_ptr = residual_ptr + row_idx * res_stride_m
    out_row_ptr = out_ptr + row_idx * out_stride_m

    col_idx = tl.arange(0, BLOCK_N)
    mask = col_idx < N

    # Load weight (shape N) - need to load it with mask
    weight_vec = tl.load(weight_ptr + col_idx, mask=mask, other=0.0)

    # Load x and residual for this row with mask
    x_row = tl.load(x_row_ptr + col_idx * x_stride_n, mask=mask, other=0.0).to(tl.float32)
    res_row = tl.load(res_row_ptr + col_idx * res_stride_n, mask=mask, other=0.0).to(tl.float32)

    # h = x + residual
    h = x_row + res_row

    # Compute mean of h^2 (only over valid elements)
    h_sq = h * h
    sum_h_sq = tl.sum(tl.where(mask, h_sq, 0.0))
    mean_h_sq = sum_h_sq / N
    rms_inv = tl.rsqrt(mean_h_sq + eps)

    # y = h * rms_inv * weight
    y = h * rms_inv * weight_vec

    # Store output with mask
    tl.store(out_row_ptr + col_idx * out_stride_n, y.to(out_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    out = torch.empty_like(x)

    # Get strides
    x_stride_m = x.stride(0)
    x_stride_n = x.stride(1)
    res_stride_m = residual.stride(0)
    res_stride_n = residual.stride(1)
    out_stride_m = out.stride(0)
    out_stride_n = out.stride(1)

    eps = 1e-06

    # Determine block size: N can be up to 8192
    # We'll use a block size that is a power of 2 >= N
    BLOCK_N = triton.next_power_of_2(N)

    # Launch kernel: one program per row
    grid = (M,)
    _fused_residual_rmsnorm_kernel[grid](
        x, residual, weight, out,
        M, N,
        x_stride_m, x_stride_n,
        res_stride_m, res_stride_n,
        out_stride_m, out_stride_n,
        eps,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=1,
    )

    return out
