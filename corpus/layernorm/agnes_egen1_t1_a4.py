import torch
import triton
import triton.language as tl
import math
from typing import Tuple, List, Optional


def _next_power_of_2(n: int) -> int:
    """Return the next power of 2 that is >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


@triton.jit
def _layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    x_stride_row,
    x_stride_col,
    y_stride_row,
    y_stride_col,
    eps,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)

    # 64-bit row offset to handle large M * stride_row
    row_offset_x = row_id.to(tl.int64) * x_stride_row
    row_offset_y = row_id.to(tl.int64) * y_stride_row

    base_x = x_ptr + row_offset_x
    base_y = y_ptr + row_offset_y

    # Offsets for the N dimension
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    # Compute column offsets in 64-bit to avoid overflow if stride is large
    col_offs_x = offs.to(tl.int64) * x_stride_col
    col_offs_y = offs.to(tl.int64) * y_stride_col

    # Load x
    x_ptrs = base_x + col_offs_x
    x_vals = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Compute mean
    total_sum = tl.sum(x_vals, axis=0)
    mu = total_sum / N

    # Compute variance (biased)
    x_centered = x_vals - mu
    x_centered_masked = tl.where(mask, x_centered, 0.0)
    sq_sum = tl.sum(x_centered_masked * x_centered_masked, axis=0)
    var = sq_sum / N

    rsqrt_var = tl.rsqrt(var + eps)

    # Load weight and bias (assume contiguous 1D)
    # Note: weight and bias are 1D tensors of size N.
    # We use the same offs and mask.
    w_ptrs = weight_ptr + offs.to(tl.int64)
    b_ptrs = bias_ptr + offs.to(tl.int64)

    weight_vals = tl.load(w_ptrs, mask=mask, other=0.0).to(tl.float32)
    bias_vals = tl.load(b_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Compute y
    y_vals = x_centered * rsqrt_var
    y_vals = y_vals * weight_vals + bias_vals

    # Store y
    y_ptrs = base_y + col_offs_y
    tl.store(y_ptrs, y_vals, mask=mask)


@triton.jit
def _layernorm_kernel_2pass(
    x_ptr,
    weight_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    x_stride_row,
    x_stride_col,
    y_stride_row,
    y_stride_col,
    eps,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)

    row_offset_x = row_id.to(tl.int64) * x_stride_row
    row_offset_y = row_id.to(tl.int64) * y_stride_row

    base_x = x_ptr + row_offset_x
    base_y = y_ptr + row_offset_y

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    col_offs_x = offs.to(tl.int64) * x_stride_col
    col_offs_y = offs.to(tl.int64) * y_stride_col

    x_ptrs = base_x + col_offs_x
    x_vals = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Pass 1: Compute mean
    total_sum = tl.sum(x_vals, axis=0)
    mu = total_sum / N

    # Pass 2: Compute variance using E[x^2] - mu^2
    # This is more numerically stable for constant rows
    x_sq = x_vals * x_vals
    x_sq_masked = tl.where(mask, x_sq, 0.0)
    sum_sq = tl.sum(x_sq_masked, axis=0)
    
    # var = E[x^2] - mu^2
    var = sum_sq / N - mu * mu
    
    # Guard against negative variance due to floating point errors
    var = tl.maximum(var, 0.0)
    
    rsqrt_var = tl.rsqrt(var + eps)

    w_ptrs = weight_ptr + offs.to(tl.int64)
    b_ptrs = bias_ptr + offs.to(tl.int64)

    weight_vals = tl.load(w_ptrs, mask=mask, other=0.0).to(tl.float32)
    bias_vals = tl.load(b_ptrs, mask=mask, other=0.0).to(tl.float32)

    x_centered = x_vals - mu
    y_vals = x_centered * rsqrt_var
    y_vals = y_vals * weight_vals + bias_vals

    y_ptrs = base_y + col_offs_y
    tl.store(y_ptrs, y_vals, mask=mask)


def kernel_fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda
    assert weight.is_cuda
    assert bias.is_cuda
    assert x.dtype == weight.dtype == bias.dtype

    M, N = x.shape
    y = torch.empty_like(x)

    x_stride_row = x.stride(0)
    x_stride_col = x.stride(1)
    y_stride_row = y.stride(0)
    y_stride_col = y.stride(1)

    BLOCK_N = _next_power_of_2(N)
    BLOCK_N = max(BLOCK_N, 1)

    grid = (M,)

    # Use 2-pass method for better numerical stability with constant rows
    _layernorm_kernel_2pass[grid](
        x, weight, bias, y,
        M, N,
        x_stride_row, x_stride_col,
        y_stride_row, y_stride_col,
        1e-05,
        BLOCK_N=BLOCK_N,
    )

    return y
