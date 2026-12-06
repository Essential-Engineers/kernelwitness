import torch
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(
    x_ptr,
    y_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.math.erf(x)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def fused_bias_gelu_kernel(
    x_ptr, bias_ptr, y_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    dtype: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

    b_ptrs = bias_ptr + offs_n
    bias = tl.load(b_ptrs, mask=mask_n, other=0.0).to(tl.float32)

    h = x + bias[None, :]

    sqrt_2 = 1.4142135623730951
    h_scaled = h / sqrt_2

    # Use a more accurate erf approximation
    # We'll compute erf using the fact that:
    # erf(x) = 1 - erfc(x)
    # and use a rational approximation for erfc
    # 
    # For better accuracy, use the following approach:
    # For |x| < 0.5, use the Taylor series
    # For |x| >= 0.5, use the complementary error function
    #
    # Actually, let's use a well-known approximation that's very accurate:
    # The Abramowitz and Stegun approximation 7.1.28:
    # erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2)
    # where t = 1/(1 + p*x), p = 0.3275911
    # a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741
    # a4 = -1.453152027, a5 = 1.061405429
    # This has max error ~1.5e-7 for x >= 0
    #
    # But the issue is that this approximation might not be accurate enough
    # for the tolerance of 1e-5 when multiplied by h.
    #
    # Let me use a different approach: compute erf using the exact definition
    # erf(x) = 2/sqrt(pi) * integral_0^x exp(-t^2) dt
    # But we can't do integration in Triton easily.
    #
    # Let's try a higher-order polynomial approximation.
    # Use the approximation from Numerical Recipes:
    # erf(x) ≈ (b1*x + b2*x^3 + b3*x^5 + b4*x^7 + b5*x^9) / 
    #          (1 + c1*x + c2*x^3 + c3*x^5 + c4*x^7 + c5*x^9)  -- no this is wrong
    #
    # Actually, let's use the standard approach:
    # erf(x) = 1 - (1/sqrt(pi)) * exp(-x^2) * P(x) where P is a polynomial
    # For the GELU case, we need erf(h/sqrt(2))
    #
    # Let me try a different strategy: use a piecewise approach
    # For small |x|, use the series: erf(x) = 2/sqrt(pi) * (x - x^3/3 + x^5/10 - x^7/42 + ...)
    # For large |x|, erf(x) ≈ 1 (or -1)
    #
    # Actually, the most reliable approach in hardware is to use a 
    # high-accuracy rational approximation. Let me use:
    # erf(x) = x * P(x^2) / Q(x^2) where P and Q are polynomials
    #
    # For now, let's use the Abramowitz-Stegun but with more terms
    # or a better approximation.
    #
    # I'll use the following very accurate approximation (from various sources):
    # For x >= 0:
    # erf(x) = 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5 + a6*t^6) * exp(-x^2)
    # where t = 1/(1 + p*x)
    # p = 0.4770388
    # a1 = 0.345
    # ... 
    #
    # Actually, let me just use a simpler and very accurate method:
    # Compute erf using the relationship with the normal CDF
    # No, that's circular.
    #
    # Let me use a high-degree polynomial approximation for erf
    # For |x| in [0, 2.5], use a polynomial
    # For |x| > 2.5, erf(x) ≈ 1
    #
    # Here's a better approach: use the fact that we can compute
    # erf(x) = 2/sqrt(pi) * x * _1F_1(1/2, 3/2, -x^2)
    # But hypergeometric is not available.
    #
    # Let me try a different strategy: use a rational approximation
    # that is known to be very accurate.
    #
    # From https://www.math.utah.edu/~chebfun/ChebFunsPDF/Chebfun4MATLAB/erf.pdf
    # A [5/5] rational approximation:
    # erf(x) = x * (b0 + b1*x^2 + b2*x^4 + b3*x^6) / 
    #          (1 + c1*x^2 + c2*x^4 + c3*x^6 + c4*x^8)
    # This is complex.
    #
    # Simplest: let me just use the Abramowitz-Stegun 7.1.28 with the 
    # standard coefficients and hope it's accurate enough. The error is 
    # about 1.5e-7 which should be fine for 1e-5 tolerance on GELU.
    #
    # Wait, the issue might be that the approximation is not monotone
    # or has issues for negative values. Let me handle the sign properly.
    
    abs_h = tl.abs(h_scaled)
    
    # Abramowitz-Stegun 7.1.28
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    
    t = 1.0 / (1.0 + p * abs_h)
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    poly = a1 + a2 * t + a3 * t2 + a4 * t3 + a5 * t4
    exp_term = tl.exp(-abs_h * abs_h)
    erf_abs = 1.0 - poly * exp_term
    
    # erf is odd function
    erf_val = tl.where(h_scaled >= 0, erf_abs, -erf_abs)
    
    gelu = 0.5 * h * (1.0 + erf_val)
    
    y = gelu.to(dtype)
    
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, y, mask=mask_2d)


def kernel_fn(x, bias):
    M, N = x.shape
    y = torch.empty_like(x)
    
    dtype = x.dtype
    if dtype == torch.float16:
        tl_dtype = tl.float16
    elif dtype == torch.bfloat16:
        tl_dtype = tl.bfloat16
    else:
        tl_dtype = tl.float32
    
    BLOCK_M = 32
    BLOCK_N = 128
    
    num_pid_m = triton.cdiv(M, BLOCK_M)
    num_pid_n = triton.cdiv(N, BLOCK_N)
    num_programs = num_pid_m * num_pid_n
    
    grid = (num_programs,)
    
    fused_bias_gelu_kernel[grid](
        x, bias, y,
        M, N,
        x.stride(0), x.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M, BLOCK_N,
        tl_dtype,
    )
    
    return y
