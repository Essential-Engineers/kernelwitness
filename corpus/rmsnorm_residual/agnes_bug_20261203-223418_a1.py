import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rms_norm_kernel(
    x_ptr, residual_ptr, weight_ptr, out_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_rm, stride_rn,
    stride_om, stride_on,
    eps: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m_start = pid_m * BLOCK_M

    rows = m_start + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    n_mask = cols < N
    m_mask = rows < M

    x_ptrs = x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xn
    r_ptrs = residual_ptr + rows[:, None] * stride_rm + cols[None, :] * stride_rn

    x_vals = tl.load(x_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    r_vals = tl.load(r_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)

    h = x_vals + r_vals

    h_masked = tl.where(n_mask[None, :], h, 0.0)
    h_sq = h_masked * h_masked
    sum_sq = tl.sum(h_sq, axis=1)
    mean_sq = sum_sq / N.to(tl.float32)
    rms_inv = tl.rsqrt(mean_sq + eps)

    w_ptrs = weight_ptr + cols
    w_vals = tl.load(w_ptrs, mask=n_mask, other=0.0).to(tl.float32)

    y = h * rms_inv[:, None] * w_vals[None, :]

    out_ptrs = out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
    out_dtype = x_ptr.dtype.element_ty
    y_out = y.to(out_dtype)
    tl.store(out_ptrs, y_out, mask=m_mask[:, None] & n_mask[None, :])


def kernel_fn(x, residual, weight):
    M, N = x.shape
    dtype = x.dtype
    out = torch.empty_like(x)

    if N == 0:
        return out

    BLOCK_N = 1
    while BLOCK_N < N:
        BLOCK_N *= 2
    BLOCK_N = min(BLOCK_N, 8192)

    if BLOCK_N <= 256:
        BLOCK_M = 32
    elif BLOCK_N <= 512:
        BLOCK_M = 16
    elif BLOCK_N <= 1024:
        BLOCK_M = 8
    elif BLOCK_N <= 2048:
        BLOCK_M = 4
    else:
        BLOCK_M = 2

    num_warps = 4
    if BLOCK_N > 2048:
        num_warps = 8

    grid = (triton.cdiv(M, BLOCK_M),)

    _fused_rms_norm_kernel[grid](
        x, residual, weight, out,
        M, N,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1),
        out.stride(0), out.stride(1),
        1e-06,
        BLOCK_M,
        BLOCK_N,
        num_warps=num_warps,
    )

    return out
