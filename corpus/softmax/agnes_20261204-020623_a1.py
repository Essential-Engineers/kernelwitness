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

    x_ptr = X + row_idx * stride_xm + col_offsets * stride_xn
    x = tl.load(x_ptr, mask=col_mask, other=float('-inf')).to(tl.float32)

    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    
    # Avoid division by zero if all elements are -inf (which leads to 0/0)
    # If x_sum is 0, we can output 0s or 1/N, but typically softmax of -inf is undefined or 0.
    # Reference PyTorch: exp(-inf - -inf) = exp(nan) = nan. 
    # But our mask uses float('-inf') for out-of-bounds.
    # The real issue is likely that we need to store back in the original dtype.
    
    y = (x_exp / x_sum).to(tl.uint16) # This is wrong, need to cast to target type
    # Actually, we should just cast the result
    result = x_exp / x_sum
    
    y_ptr = Y + row_idx * stride_ym + col_offsets * stride_yn
    tl.store(y_ptr, result, mask=col_mask)


def kernel_fn(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty_like(x)
    
    # Find next power of 2
    BLOCK_SIZE = 1
    # We want BLOCK_SIZE >= N
    while BLOCK_SIZE < N:
        BLOCK_SIZE *= 2
    # To avoid huge register usage for N=8192, let's cap it if necessary, 
    # but 8192 elements per row might be heavy. 
    # However, since N <= 8192, a single block per row is fine.
    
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
