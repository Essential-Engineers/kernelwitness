import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    X, Y,
    N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < N

    # Load row
    x_ptr = X + row_idx * stride_xm + col_offsets * stride_xn
    x = tl.load(x_ptr, mask=col_mask, other=0.0)

    # Compute max for numerical stability
    x_max = tl.max(x, axis=0)
    # Subtract max
    x_shifted = x - x_max
    # Compute exp
    x_exp = tl.exp(x_shifted)
    # Compute sum
    x_sum = tl.sum(x_exp, axis=0)
    # Compute softmax
    x_soft = x_exp / x_sum
    # Store result
    y_ptr = Y + row_idx * stride_ym + col_offsets * stride_yn
    tl.store(y_ptr, x_soft, mask=col_mask)


def kernel_fn(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda, "Input must be on CUDA"
    M, N = x.shape
    y = torch.empty_like(x)
    
    # Choose block size based on N
    # For N up to 8192, we can use a block size that's a power of 2
    # We'll use a block size that covers N
    # Triton requires block sizes to be powers of 2
    # Let's find the next power of 2 >= N
    import math
    BLOCK_SIZE = 1
    while BLOCK_SIZE < N:
        BLOCK_SIZE *= 2
    # Cap block size to reasonable value (e.g., 1024 or 2048)
    # But N can be up to 8192, so let's allow up to 8192
    # Actually, for large N we might need to split, but let's start with one block per row
    # If N > BLOCK_SIZE_MAX, we may need multiple blocks, but let's keep it simple
    # For N up to 8192, BLOCK_SIZE can be 8192
    # But register pressure might be an issue. Let's cap at 1024 or 2048
    # Actually, let's just use the next power of 2 up to N, but not exceeding some limit
    # For safety, let's use BLOCK_SIZE = max(2, next power of 2 <= 1024) if N <= 1024, else 1024?
    # No, let's just use the full N rounded up to next power of 2.
    
    grid = (M,)
    softmax_kernel[grid](
        x, y,
        N,
        x.stride(0), x.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    return y
