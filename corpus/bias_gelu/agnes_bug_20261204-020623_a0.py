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

    sqrt_2 = 1.4142135623730951
    h_scaled = h / sqrt_2

    # Approximation of erf using Abramowitz-Stegun or rational approximation
    # Using a polynomial approximation for erf: erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)
    # where t = 1 / (1 + p*x), p = 0.3275911
    # This gives about 1e-7 accuracy which is sufficient
    # For better accuracy, we can use the following:
    # erf(x) = 1 - (1/sqrt(pi)) * exp(-x^2) * (c1/(x) + c1*c2/(x^3) + ...)
    # But simpler: use the polynomial approximation by Abramowitz & Stegun 7.1.26
    
    abs_h = tl.abs(h_scaled)
    # For |h_scaled|, compute erf approximation
    # Use the approximation: erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2)
    # where t = 1 / (1 + p*x), p = 0.3275911
    # But actually, the standard erf approximation is:
    # erf(x) = 1 - (1/sqrt(pi)) * exp(-x^2) * (c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4)
    # For GELU, we need erf(h/sqrt(2))
    # Let's use a simple approximation that's accurate enough
    
    # Using the approximation: erf(x) ≈ 1 - exp(-x^2) * (a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4) / (a0*x + a1*x^2 + a2*x^3 + a3*x^4 + a4*x^5 + 1)
    # Actually, let me use the well-known approximation:
    # erf(x) = 1 - (1.0/sqrt(pi)) * exp(-x*x) * (c1/(x) + c1*c2/(x^3) + ...)
    # But for numerical stability, let's use a rational approximation.
    
    # A good approximation for erf(x) for x >= 0:
    # erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)
    # where t = 1 / (1 + p*x), p = 0.3275911
    # a1=0.254829592, a2=-0.284496736, a3=1.421413741, a4=-1.453152027, a5=1.061405429
    
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    
    t = 1.0 / (1.0 + p * abs_h)
    poly = a1 + a2 * t + a3 * t * t + a4 * t * t * t + a5 * t * t * t * t
    exp_term = tl.exp(-abs_h * abs_h)
    erf_approx = 1.0 - poly * exp_term
    erf_approx = tl.where(h_scaled >= 0, erf_approx, -erf_approx)
    
    gelu = 0.5 * h * (1.0 + erf_approx)
    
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
    
    BLOCK_M = 64
    BLOCK_N = 64
    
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
