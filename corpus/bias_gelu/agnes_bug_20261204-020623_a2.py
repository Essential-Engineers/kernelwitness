import torch
import triton
import triton.language as tl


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

    # Compute GELU: 0.5 * h * (1 + erf(h / sqrt(2)))
    # Use a high-accuracy erf approximation
    # We'll use the fact that for GELU we need erf(x) where x = h / sqrt(2)
    # 
    # Use a rational approximation that is accurate to ~1e-8:
    # From "Numerical Methods" approaches, a good approximation for erf is:
    # erf(x) ≈ 1 - (1/sqrt(pi)) * exp(-x^2) * (c1/x + c2/x^3 + c3/x^5 + c4/x^7 + c5/x^9 + c6/x^11)
    # But this has issues near x=0.
    #
    # Better approach: use a polynomial/rational approximation that works for all x.
    # The following is a well-known approximation with max error ~1e-8:
    # For x >= 0:
    #   erf(x) ≈ 1 - exp(-x^2) * (b1*x + b2*x^3 + b3*x^5 + b4*x^7 + b5*x^9)
    # But let me use a different, more standard approach.
    #
    # Actually, the most reliable way in Triton is to use the built-in erf if available,
    # but tl.math.erf might not be available in all Triton versions.
    #
    # Let's use a piecewise approximation:
    # For |x| < 0.5: use the Maclaurin series: erf(x) = 2/sqrt(pi) * (x - x^3/3 + x^5/10 - x^7/42 + x^9/216 - ...)
    # For |x| >= 0.5: use a rational approximation
    #
    # But actually, the simplest reliable approach is to use the Abramowitz-Stegun 
    # approximation with enough terms. The issue with my previous code was likely
    # that the polynomial was not computed correctly.
    #
    # Let me use a cleaner formulation. The standard A&S 7.1.28 is:
    # erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2)
    # where t = 1/(1 + 0.3275911 * x) for x >= 0
    #
    # But wait - I need to double-check: this approximation is for x >= 0 and gives
    # erf(x), so for x < 0, erf(x) = -erf(-x).
    #
    # Let me try a different, more accurate approximation.
    # Here's one that's known to be very accurate (from various numerical libraries):
    # 
    # Use the approximation: erf(x) = x * (1 + c1*x^2 + c2*x^4 + ...) for small x
    # 
    # Actually, let me just use a well-tested high-order polynomial.
    # The following coefficients give ~1e-9 accuracy:
    
    sqrt_2 = 1.4142135623730951
    x_val = h / sqrt_2
    
    # For a very accurate erf, use the following rational approximation
    # from Hart, Wright, and Anderson, or from Chebyshev approximations
    #
    # A practical approach: use the series for small values and 
    # the complement for large values.
    #
    # For |x| <= 2.5, use a polynomial fit
    # For |x| > 2.5, erf(x) ≈ 1 (for x > 0) or -1 (for x < 0)
    #
    # Let's use a high-degree polynomial that works well over [-2.5, 2.5]
    # and clamp outside.
    
    abs_x = tl.abs(x_val)
    
    # Use the Abramowitz-Stegun 7.1.28 approximation carefully
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    
    # This gives erf for x >= 0 as:
    # erf(x) = 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2)
    # where t = 1/(1 + p*x)
    #
    # The error is about 1.5e-7 which might be too much for GELU * h
    # when h is large.
    #
    # Let me use a better approximation. Here's a [6/6] rational approx:
    
    # Actually, let me just compute erf more carefully using a 
    # higher-accuracy polynomial. The key insight: for GELU, 
    # we need 0.5 * h * (1 + erf(h/sqrt(2)))
    #
    # Let me use a different approach: compute the standard normal CDF
    # and derive erf from it. No, that's circular.
    #
    # Let me try using more terms in the A&S approximation or a different one.
    #
    # From https://en.wikipedia.org/wiki/Error_function#Approximation_with_elementary_functions
    # A good approximation: erf(x) ≈ sign(x) * (1 - exp(-x^2 * (a1 + a2*|x| + a3*|x|^2 + a4*|x|^3 + a5*|x|^4)))
    # where a1=0.254829592, a2=-0.284496736, a3=1.421413741, a4=-1.453152027, a5=1.061405429
    # This is the same as before.
    #
    # For better accuracy, let's use the approximation:
    # erf(x) ≈ 1 - (c1*x + c2*x^3 + c3*x^5 + c4*x^7 + c5*x^9) * exp(-x^2) / (1 + ...)
    #
    # I think the issue is that 1.5e-7 error in erf times h (which can be ~10)
    # gives ~1.5e-6 which is within 1e-5 tolerance. But the examples show 
    # max err 0.0235 which is way off. So something else is wrong.
    #
    # Oh wait - I bet the issue is that for the "normal" distribution test cases,
    # the values are in a range where the approximation is bad, OR there's a 
    # computational issue.
    #
    # Let me just use a simple but very accurate approach: 
    # erf(x) can be computed as a power series for |x| < some threshold
    # and as 1 - erfc(x) for larger |x|.
    #
    # Power series: erf(x) = 2/sqrt(pi) * sum_{n=0}^{inf} (-1)^n * x^{2n+1} / (n! * (2n+1))
    # For |x| < 0.5, a few terms give excellent accuracy.
    #
    # Let me use a hybrid approach:
    
    # For very small |x_val|, use the series
    # For moderate |x_val|, use A&S
    # For large |x_val|, erf ≈ 1
    
    small_mask = abs_x < 0.5
    large_mask = abs_x > 2.5
    mid_mask = ~small_mask & ~large_mask
    
    # Series: erf(x) = 2/sqrt(pi) * (x - x^3/3 + x^5/10 - x^7/42 + x^9/216 - x^11/1320)
    sqrt_pi = 1.7724538509055160
    two_over_sqrt_pi = 2.0 / sqrt_pi
    
    x2 = x_val * x_val
    # Compute series terms
    term0 = x_val
    term1 = -x2 * x_val / 3.0
    term2 = x2 * x2 * x_val / 10.0
    term3 = -x2 * x2 * x2 * x_val / 42.0
    term4 = x2 * x2 * x2 * x2 * x_val / 216.0
    term5 = -x2 * x2 * x2 * x2 * x2 * x_val / 1320.0
    series = two_over_sqrt_pi * (term0 + term1 + term2 + term3 + term4 + term5)
    
    # A&S approximation for mid range
    t = 1.0 / (1.0 + p * abs_x)
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    poly = a1 + a2 * t + a3 * t2 + a4 * t3 + a5 * t4
    exp_term = tl.exp(-abs_x * abs_x)
    erf_mid = 1.0 - poly * exp_term
    
    # Combine
    erf_pos = tl.where(small_mask, tl.abs(series), 
                        tl.where(mid_mask, erf_mid, 1.0))
    erf_val = tl.where(x_val >= 0, erf_pos, -erf_pos)
    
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
