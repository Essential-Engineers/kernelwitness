import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_kernel(
    x_ptr, res_ptr, weight_ptr, out_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_rm, stride_rn,
    stride_om, stride_on,
    BLOCK_N: tl.constexpr,
    eps: tl.constexpr,
):
    # pid = row index
    row = tl.program_id(0)

    # Load x and residual for this row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = tl.load(x_ptr + row * stride_xm + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
    res_row = tl.load(res_ptr + row * stride_rm + cols * stride_rn, mask=mask, other=0.0).to(tl.float32)

    h = x_row + res_row

    # Compute sum of squares for this row
    h_sq = h * h
    sum_sq = tl.sum(h_sq, axis=0)

    # mean over N dimension
    mean_sq = sum_sq / N

    # rsqrt(mean_sq + eps)
    scale = tl.rsqrt(mean_sq + eps)

    # Load weight
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # y = h * scale * w
    y = h * scale * w

    # Store output, cast back to the input dtype
    out_row = out_ptr + row * stride_om + cols * stride_on
    tl.store(out_row, y.to(out_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x, residual, weight):
    """
    Fused residual add + RMSNorm.

    Args:
        x: (M, N) tensor on CUDA, dtype in {float32, float16, bfloat16}
        residual: same shape as x
        weight: (N,) tensor, same dtype as x

    Returns:
        y: (M, N) tensor, same dtype and shape as x
    """
    assert x.is_cuda and residual.is_cuda and weight.is_cuda
    assert x.shape == residual.shape
    assert weight.shape == (x.shape[1],)

    M, N = x.shape
    out = torch.empty_like(x)

    # Determine block size: cover all of N in one block if possible
    # For N up to 8192, use a block that is a power of 2 >= N, capped at 8192
    BLOCK_N = max(triton.next_power_of_2(N), 1)
    # Cap block size at 8192 to avoid excessive shared memory
    if BLOCK_N > 8192:
        BLOCK_N = 8192

    # For N > 8192 we would need multiple blocks, but N <= 8192 per spec
    # Grid: one program per row
    grid = (M,)

    _fused_rmsnorm_kernel[grid](
        x, residual, weight, out,
        M, N,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_N=BLOCK_N,
        eps=1e-06,
        num_warps=8,
    )

    return out
