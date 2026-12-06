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
    x_val = h / sqrt_2
    abs_x = tl.abs(x_val)

    # Use a high-accuracy erf approximation
    # For |x| < 1.0, use the Taylor series (very accurate)
    # For |x| >= 1.0, use a rational approximation or the A&S formula
    #
    # Taylor series: erf(x) = 2/sqrt(pi) * sum_{n=0}^{N} (-1)^n x^{2n+1} / (n! (2n+1))
    # We'll use up to n=8 for |x| < 1.0
    
    sqrt_pi = 1.7724538509055160
    two_over_sqrt_pi = 2.0 / sqrt_pi

    x2 = x_val * x_val

    # Build the series incrementally
    term = x_val  # n=0: x
    total = term
    # n=1: -x^3/3
    term = -term * x2 / 3.0
    total = total + term
    # n=2: x^5/10
    term = -term * x2 / 5.0
    total = total + term
    # n=3: -x^7/42
    term = -term * x2 / 7.0
    total = total + term
    # n=4: x^9/216
    term = -term * x2 / 9.0
    total = total + term
    # n=5: -x^11/1320
    term = -term * x2 / 11.0
    total = total + term
    # n=6: x^13/10810
    term = -term * x2 / 13.0
    total = total + term
    # n=7: -x^15/90090
    term = -term * x2 / 15.0
    total = total + term
    # n=8: x^17/817200
    term = -term * x2 / 17.0
    total = total + term

    erf_series = two_over_sqrt_pi * total

    # For larger |x|, use the A&S approximation
    # erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2)
    # where t = 1/(1 + p*|x|), p = 0.3275911
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429

    t = 1.0 / (1.0 + p * abs_x)
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    poly = a1 + a2 * t + a3 * t2 + a4 * t3 + a5 * t4
    exp_term = tl.exp(-abs_x * abs_x)
    erf_as = 1.0 - poly * exp_term

    # Combine: use series for |x| < 1.0, A&S otherwise
    use_series = abs_x < 1.0
    erf_pos = tl.where(use_series, tl.abs(erf_series), erf_as)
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
