import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr, y_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE

    col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < N
    row_offsets = row_idx * stride_xm + col_offsets * stride_xn

    x = tl.load(x_ptr + row_offsets, mask=col_mask, other=-float('inf'))

    # Compute row max and sum in float32 for numerical stability
    x_f32 = x.to(tl.float32)
    row_max = tl.max(x_f32, axis=0)
    x_shifted = x_f32 - row_max
    x_exp = tl.exp(x_shifted)
    row_sum = tl.sum(x_exp, axis=0)

    y = (x_exp / row_sum).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row_idx * stride_ym + col_offsets * stride_yn, y, mask=col_mask)


def kernel_fn(x):
    assert x.is_cuda
    M, N = x.shape
    y = torch.empty_like(x)
    dtype = x.dtype

    # Use a single block per row if N fits, else split into multiple blocks
    # We'll use BLOCK_SIZE = next_power_of_2(N) capped at some reasonable value
    # For N <= 1024, use 1 block per row with BLOCK_SIZE = next_pow2(N)
    # For N > 1024, we need multiple blocks. But softmax requires the full row.
    # So for N > 1024, we still need to handle it. Let's use BLOCK_SIZE = 1024 for N > 1024
    # and have multiple blocks per row. But then we need to reduce across blocks.
    # Simpler approach: always use BLOCK_SIZE = next_power_of_2(N) if N <= 8192, but that might be too large.
    # Let's cap BLOCK_SIZE at 1024 and use multiple blocks per row.
    # Actually, let's just use a single kernel that handles the full row in one block.
    # If N is up to 8192, we can use BLOCK_SIZE = 1024 and have ceil(N/1024) blocks per row.
    # But that requires cross-block reduction which is complex.
    
    # Alternative: use a single block per row with BLOCK_SIZE = next_pow2(N).
    # For N=8192, next_pow2 = 8192 which is fine for shared memory? 8192 * 4 bytes = 32KB, which is within limits.
    # Let's just use next_pow2(N) as BLOCK_SIZE and 1 block per row.
    
    BLOCK_SIZE = triton.next_power_of_2(N)
    # Cap at 8192 to be safe, but N is at most 8192 so next_pow2(N) <= 8192
    grid = (M, 1)
    
    _softmax_kernel[grid](
        x, y,
        M, N,
        x.stride(0), x.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y
