import torch
import triton
import triton.language as tl


@triton.jit
def _fused_bias_gelu_kernel(
    X, Y, Bias,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # 2D block index
    pid = tl.program_id(0)
    num_blocks_m = tl.cdiv(M, BLOCK_M)
    num_blocks_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_blocks_n
    pid_n = pid % num_blocks_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load x block
    x_ptrs = X + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

    # Load bias
    bias_ptrs = Bias + offs_n
    bias = tl.load(bias_ptrs, mask=mask_n, other=0.0).to(tl.float32)

    # h = x + bias
    h = x + bias[None, :]

    # GELU exact: 0.5 * h * (1 + erf(h / sqrt(2)))
    # sqrt(2) = 1.4142135623730951
    sqrt_2: tl.constexpr = 1.4142135623730951
    y = 0.5 * h * (1.0 + tl.erf(h / sqrt_2))

    # Write output
    y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, y, mask=mask_2d)


def kernel_fn(x, bias):
    """
    x: (M, N) tensor on CUDA, dtype float32/float16/bfloat16, may be non-contiguous.
    bias: (N,) tensor on CUDA, same dtype as x.
    Returns: y of shape (M, N), same dtype as x, computed as GELU(x + bias) in float32.
    """
    assert x.is_cuda and bias.is_cuda
    assert x.dim() == 2 and bias.dim() == 1
    M, N = x.shape
    assert bias.shape[0] == N

    dtype = x.dtype
    y = torch.empty_like(x, device=x.device, dtype=dtype)

    # Choose block sizes
    BLOCK_M = 128
    BLOCK_N = min(128, triton.next_power_of_2(N))
    # Clamp BLOCK_N to at least 1
    if BLOCK_N < 1:
        BLOCK_N = 1

    # Number of programs: ceil(M/BLOCK_M) * ceil(N/BLOCK_N)
    num_blocks_m = triton.cdiv(M, BLOCK_M)
    num_blocks_n = triton.cdiv(N, BLOCK_N)
    num_programs = num_blocks_m * num_blocks_n

    _fused_bias_gelu_kernel[ (num_programs, ) ](
        x, y, bias,
        M, N,
        x.stride(0), x.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4, num_stages=3,
    )

    return y
