import torch
import triton
import triton.language as tl


@triton.jit
def _row_softmax_kernel(
    x_ptr, y_ptr,
    M, N,
    sx_m, sx_n,
    sy_m, sy_n,
    BLOCK_N: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Load the row with proper strides (handles non-contiguous / transposed)
    x_offsets = row * sx_m + cols * sx_n
    x = tl.load(x_ptr + x_offsets, mask=mask, other=-float('inf'))
    x = x.to(tl.float32)

    # Numerically stable softmax
    x_max = tl.max(x, axis=0)
    x_sub = x - x_max
    exp_x = tl.exp(x_sub)
    exp_sum = tl.sum(exp_x, axis=0)
    y = exp_x / exp_sum

    # Cast back to output dtype
    y = y.to(OUT_DTYPE)

    # Store
    y_offsets = row * sy_m + cols * sy_n
    tl.store(y_ptr + y_offsets, y, mask=mask)


def kernel_fn(x):
    M, N = x.shape
    sx_m, sx_n = x.stride()

    # Allocate output with same shape and dtype
    y = torch.empty_like(x)
    sy_m, sy_n = y.stride()

    # Determine output dtype for the kernel
    dtype_str = x.dtype
    if dtype_str == torch.float16:
        out_dtype = tl.float16
    elif dtype_str == torch.bfloat16:
        out_dtype = tl.bfloat16
    else:
        out_dtype = tl.float32

    # Choose block size: power of 2 >= N, capped at 8192
    BLOCK_N = triton.next_power_of_2(N)
    if BLOCK_N > 8192:
        BLOCK_N = 8192

    # Ensure at least 1
    if BLOCK_N < 1:
        BLOCK_N = 1

    # Launch kernel
    grid = (M,)
    _row_softmax_kernel[grid](
        x, y,
        M, N,
        sx_m, sx_n,
        sy_m, sy_n,
        BLOCK_N=BLOCK_N,
        OUT_DTYPE=out_dtype,
        num_warps=8,
    )

    return y
