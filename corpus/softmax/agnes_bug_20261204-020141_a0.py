import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr, y_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(
        x_ptr + row * stride_xm + cols * stride_xn,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    # Numerically stable: subtract max
    x_max = tl.max(x, axis=0)
    x_sub = x - x_max
    exp_vals = tl.exp(x_sub)

    # Masked values should contribute 0 to sum; but exp(0 - max) when masked
    # We set masked x to 0 before; after subtracting max, masked values become -x_max,
    # exp(-x_max) is not 0. Better: recompute with masked load and mask on sum.
    # Actually, to be safe, mask the exp values.
    exp_vals = tl.where(mask, exp_vals, 0.0)
    denom = tl.sum(exp_vals, axis=0)

    y_vals = exp_vals / denom
    y_vals = tl.where(mask, y_vals, 0.0)

    y_ptr_off = y_ptr + row * stride_ym + cols * stride_yn
    tl.store(y_ptr_off, y_vals.to(y_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda, "Input must be on CUDA"
    assert x.ndim == 2, "Input must be 2-D"

    M, N = x.shape
    in_dtype = x.dtype

    y = torch.empty_like(x)

    # Choose block size: next power of 2 >= N, capped at a reasonable value
    # For N up to 8192, use blocks up to 8192
    if N <= 1024:
        BLOCK_N = 1024
    elif N <= 2048:
        BLOCK_N = 2048
    elif N <= 4096:
        BLOCK_N = 4096
    else:
        BLOCK_N = 8192

    # Ensure BLOCK_N is a power of 2 and at least N
    # Actually BLOCK_N as above are powers of 2 and >= N for the chosen range.
    # But if N=8192, BLOCK_N=8192 is fine.

    # Get strides
    stride_xm = x.stride(0)
    stride_xn = x.stride(1)
    stride_ym = y.stride(0)
    stride_yn = y.stride(1)

    _softmax_kernel[(M,)](
        x, y,
        M, N,
        stride_xm, stride_xn,
        stride_ym, stride_yn,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )

    return y
