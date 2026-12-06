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
    # Use a high-accuracy approximation for erf.
    # The standard Abramowitz-Stegun approximation has max error ~1.5e-7, but we need better.
    # Let's use a more accurate polynomial approximation.
    # erf(x) = 1 - exp(-x^2) * (b0 + b1*x + b2*x^2 + b3*x^3 + b4*x^4 + b5*x^5) / (1 + c1*x + c2*x^2 + c3*x^3)
    # Actually, a common and accurate way is to use the fact that we can compute erf via the standard normal CDF.
    # Or use a series expansion.
    # For now, let's use a better approximation from Numerical Recipes or similar.
    # Let's use the one from: https://www.johndcook.com/blog/2019/08/07/gelu-approximation/
    # Actually, let's use a high-order polynomial approximation that is more accurate.
    
    # A very accurate approximation for erf(x) for x >= 0:
    # erf(x) ≈ 1 - exp(-x^2) * (c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4 + c5*x^5 + c6*x^6 + c7*x^7) / (1 + d1*x + d2*x^2 + d3*x^3 + d4*x^4)
    # But implementing this is complex.
    
    # Let's use a simpler approach: use a Taylor series for |z| < 0.5 and the complement for larger.
    # Or just use a known good approximation.
    
    # Let's use the following: 
    # erf(x) = sign(x) * (1 - exp(-x^2) * P(x^2))
    # where P is a polynomial.
    # We'll use the approximation from Abramowitz and Stegun, eq 26.2.17, which is quite accurate.
    # erf(x) ≈ sign(x) * (1 - t * exp(-x^2) * (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5))
    # where t = 1/(1 + 0.5*|x|)
    # This has max error 1.5e-7. But our tolerance is 1e-5, so it should be fine?
    # Wait, the previous test failed with max abs err 0.0838 for normal distribution.
    # That means the approximation was very bad.
    # Let's check the coefficients.
    # a1 = 0.254829592, a2 = -0.284496736, a3 = 1.42141354, a4 = -1.7148537, a5 = 1.363891
    # This is the standard one. Why did it fail?
    # Ah, I see. In the previous code, I used:
    # poly = ((((a1 * t + a2) * t + a3) * t + a4) * t + a5) * t + a6
    # But the standard formula is:
    # erf(x) ≈ sign(x) * (1 - exp(-x^2) * (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5))
    # My code had a6 and an extra *t at the end.
    # Let's re-implement correctly.
    
    z = h * 0.70710678118654752440
    abs_z = tl.abs(z)
    z2 = z * z
    exp_neg_z2 = tl.exp(-z2)
    
    t = 1.0 / (1.0 + 0.5 * abs_z)
    
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.42141354
    a4 = -1.7148537
    a5 = 1.363891
    
    # P = a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
    P = a1 * t
    P = P + a2 * t * t
    P = P + a3 * t * t * t
    P = P + a4 * t * t * t * t
    P = P + a5 * t * t * t * t * t
    
    erf_abs = 1.0 - exp_neg_z2 * P
    erf_z = tl.where(z >= 0, erf_abs, -erf_abs)
    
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
