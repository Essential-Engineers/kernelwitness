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

    # Set masked values to -inf so exp -> 0
    x = tl.where(mask, x, -float('inf'))

    # Numerically stable: subtract max
    x_max = tl.max(x, axis=0)
    x_sub = x - x_max
    exp_vals = tl.exp(x_sub)

    # Masked values already produced 0 via -inf
    denom = tl.sum(exp_vals, axis=0)
    denom_safe = tl.where(denom == 0.0, 1.0, denom)

    y_vals = exp_vals / denom_safe

    y_ptr_off = y_ptr + row * stride_ym + cols * stride_yn
    tl.store(y_ptr_off, y_vals.to(y_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda, "Input must be on CUDA"
    assert x.ndim == 2, "Input must be 2-D"

    M, N = x.shape
    in_dtype = x.dtype

    y = torch.empty_like(x)

    # Choose block size: next power of 2 >= N, capped at a reasonable value
    if N <= 1024:
        BLOCK_N = 1024
    elif N <= 2048:
        BLOCK_N = 2048
    elif N <= 4096:
        BLOCK_N = 4096
    else:
        BLOCK_N = 8192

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
