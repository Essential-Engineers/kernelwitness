import torch
import triton
import triton.language as tl


@triton.jit
def _gelu_erf_kernel(
    x_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_bias_n,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Compute the program ID in the 2D grid
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Offsets in the M and N dimensions
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Masks to prevent out-of-bound access
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # Compute the base pointers for x and bias
    # x: shape (M, N), strides: (stride_xm, stride_xn)
    # x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # bias: shape (N,), stride: (stride_bias_n,)
    bias_ptrs = bias_ptr + offs_n * stride_bias_n
    bias = tl.load(bias_ptrs, mask=mask_n, other=0.0)

    # Compute h = x + bias
    x = x.to(tl.float32)
    bias = bias.to(tl.float32)
    h = x + bias[None, :]

    # Compute y = 0.5 * h * (1 + erf(h / sqrt(2)))
    # We need to compute erf. Since triton.language doesn't have erf, we use an approximation.
    # We'll use the Abramowitz and Stegun approximation for erf.
    # erf(x) ≈ sign(x) * (1 - ((((a1*t + a2)*t) + a3)*t + a4)*t + a5)*t*exp(-x*x))
    # where t = 1/(1 + 0.5*|x|)
    # This is accurate to about 1.5e-7.
    
    # Scale h by 1/sqrt(2)
    z = h * 0.70710678118654752440
    abs_z = tl.abs(z)
    z2 = z * z
    exp_neg_z2 = tl.exp(-z2)
    
    # Compute t
    t = 1.0 / (1.0 + 0.5 * abs_z)
    
    # Coefficients for the erf approximation
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.42141354
    a4 = -1.7148537
    a5 = 1.363891
    a6 = -0.396034
    
    # Compute the polynomial
    poly = ((((a1 * t + a2) * t + a3) * t + a4) * t + a5) * t + a6
    erf_abs = 1.0 - exp_neg_z2 * poly
    # Apply sign
    erf_z = tl.where(z >= 0, erf_abs, -erf_abs)
    
    # y = 0.5 * h * (1 + erf_z)
    y = 0.5 * h * (1.0 + erf_z)
    
    # Store the result
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, y.to(y_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty_like(x, device=x.device, dtype=x.dtype)
    
    # Set block sizes
    BLOCK_M = 32
    BLOCK_N = 32
    # Make sure blocks don't exceed N
    if N <= 32:
        BLOCK_N = 32
    elif N <= 64:
        BLOCK_N = 64
    elif N <= 128:
        BLOCK_N = 128
    else:
        BLOCK_N = 128  # Cap at 128 to keep register usage reasonable
    
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    
    # Get strides
    stride_xm = x.stride(0)
    stride_xn = x.stride(1)
    stride_bias_n = bias.stride(0)
    stride_ym = y.stride(0)
    stride_yn = y.stride(1)
    
    _gelu_erf_kernel[grid](
        x, bias, y,
        M, N,
        stride_xm, stride_xn,
        stride_bias_n,
        stride_ym, stride_yn,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return y
