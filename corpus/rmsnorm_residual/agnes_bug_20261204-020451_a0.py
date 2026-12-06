import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr, residual_ptr, weight_ptr, y_ptr,
    M, N,
    x_stride_m, x_stride_n,
    res_stride_m, res_stride_n,
    eps,
    BLOCK_N: tl.constexpr,
):
    # Each block handles one row (one M index)
    pid = tl.program_id(0)
    m = pid

    # Compute row pointer offsets
    # x and residual are 2D: shape (M, N)
    # We need to iterate over N in chunks of BLOCK_N
    n_start = 0
    # Number of blocks in N
    # For simplicity, one block per row, looping over N
    # Load weight
    w = tl.load(weight_ptr + tl.arange(0, BLOCK_N)).to(tl.float32)

    # Accumulate sum of squares
    sum_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    x_row_ptr = x_ptr + m * x_stride_m
    res_row_ptr = residual_ptr + m * res_stride_m
    y_row_ptr = y_ptr + m * N

    # Loop over N in chunks
    for n_off in tl.range(0, N, BLOCK_N):
        n_idx = n_off + tl.arange(0, BLOCK_N)
        mask = n_idx < N

        # Load x and residual
        x_val = tl.load(x_row_ptr + n_idx * x_stride_n, mask=mask, other=0.0).to(tl.float32)
        res_val = tl.load(res_row_ptr + n_idx * res_stride_n, mask=mask, other=0.0).to(tl.float32)

        h_val = x_val + res_val

        # Accumulate sum of squares
        sum_sq += h_val * h_val

        # Store h temporarily? No, we need to store y = h * scale * weight
        # But we need the mean first. So we need two passes or store h.
        # Since N can be up to 8192 and we're doing this per row,
        # we'll do two passes: first compute sum_sq, then compute y.
        # Actually, let's store h values in a buffer? That's expensive.
        # Better: two passes over the row.
        # But that doubles memory reads.
        # Alternative: if BLOCK_N covers all of N, we can keep h in registers.
        # Let's just do two passes for generality.

    # Compute mean
    mean_sq = tl.sum(sum_sq) / N
    scale = 1.0 / tl.sqrt(mean_sq + eps)

    # Second pass to compute y
    for n_off in tl.range(0, N, BLOCK_N):
        n_idx = n_off + tl.arange(0, BLOCK_N)
        mask = n_idx < N

        x_val = tl.load(x_row_ptr + n_idx * x_stride_n, mask=mask, other=0.0).to(tl.float32)
        res_val = tl.load(res_row_ptr + n_idx * res_stride_n, mask=mask, other=0.0).to(tl.float32)
        w_val = tl.load(weight_ptr + n_idx, mask=mask, other=0.0).to(tl.float32)

        h_val = x_val + res_val
        y_val = h_val * scale * w_val

        # Cast back to original dtype
        # We'll store in y, and the output dtype will be handled by the cast
        tl.store(y_row_ptr + n_idx, y_val.to(y_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x, residual, weight):
    """
    Fused residual add + RMSNorm.

    Args:
        x: Input tensor of shape (M, N), CUDA tensor
        residual: Residual tensor of shape (M, N), CUDA tensor
        weight: Weight tensor of shape (N,), CUDA tensor

    Returns:
        y: Output tensor of shape (M, N), same dtype as x, on CUDA
    """
    M, N = x.shape
    dtype = x.dtype
    device = x.device

    # Create output tensor
    y = torch.empty_like(x)

    # Determine block size for N
    # Use a reasonable block size that fits in shared memory
    # N can be up to 8192
    BLOCK_N = min(N, 1024)  # 1024 elements per chunk
    # Adjust to be power of 2 for better performance
    BLOCK_N = triton.next_power_of_2(BLOCK_N)

    # Launch kernel
    grid = (M,)
    fused_add_rmsnorm_kernel[grid](
        x, residual, weight, y,
        M, N,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1),
        1e-06,
        BLOCK_N=BLOCK_N,
    )

    return y
