import torch
import triton
import triton.language as tl


@triton.jit
def _fused_res_rmsnorm_kernel(
    X, Residual, Weight, Out,
    M, N,
    stride_xm, stride_xn,
    stride_rm, stride_rn,
    stride_om, stride_on,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_BLOCKS: tl.constexpr,
):
    # Each program handles one row (m)
    pid = tl.program_id(axis=0)
    m = pid

    # Compute start indices
    x_ptr = X + m * stride_xm
    r_ptr = Residual + m * stride_rm
    out_ptr = Out + m * stride_om

    acc_sum_sq = 0.0
    h_row = tl.zeros([BLOCK_N], dtype=tl.float32)

    for n_off in tl.static_range(N_BLOCKS):
        n_start = n_off * BLOCK_N
        cols = n_start + tl.arange(0, BLOCK_N)
        col_mask = cols < N

        x_vals = tl.load(x_ptr + cols * stride_xn, mask=col_mask, other=0.0).to(tl.float32)
        r_vals = tl.load(r_ptr + cols * stride_rn, mask=col_mask, other=0.0).to(tl.float32)
        h_vals = x_vals + r_vals
        h_row = h_vals
        sq = h_vals * h_vals
        acc_sum_sq += tl.sum(tl.where(col_mask, sq, 0.0), axis=0)

    # Compute mean
    mean_sq = acc_sum_sq / N
    scale = 1.0 / tl.sqrt(mean_sq + eps)

    # Reload h, apply scale and weight, store
    for n_off in tl.static_range(N_BLOCKS):
        n_start = n_off * BLOCK_N
        cols = n_start + tl.arange(0, BLOCK_N)
        col_mask = cols < N

        x_vals = tl.load(x_ptr + cols * stride_xn, mask=col_mask, other=0.0).to(tl.float32)
        r_vals = tl.load(r_ptr + cols * stride_rn, mask=col_mask, other=0.0).to(tl.float32)
        h_vals = x_vals + r_vals

        w_vals = tl.load(Weight + cols, mask=col_mask, other=0.0).to(tl.float32)
        y_vals = h_vals * scale * w_vals

        tl.store(out_ptr + cols * stride_on, y_vals, mask=col_mask)


def kernel_fn(x, residual, weight):
    assert x.is_cuda
    assert residual.is_cuda
    assert weight.is_cuda
    assert x.shape == residual.shape
    M, N = x.shape
    out = torch.empty_like(x)

    if M == 0:
        return out

    # Choose block size
    # We'll use a single block of N if N is small enough, else multiple blocks
    # For simplicity, use BLOCK_N = min(N, 1024) padded, and loop over N in blocks
    # Actually, since N can be up to 8192, let's use BLOCK_N=1024 and loop
    # But we need N_BLOCKS to be constexpr. Let's compute it dynamically.
    
    # Use a single-pass approach: load entire row in multiple chunks
    # BLOCK_N should be a power of 2 for efficiency
    BLOCK_N = 1024
    N_BLOCKS = (N + BLOCK_N - 1) // BLOCK_N

    # Launch kernel with M programs
    # Each program handles one row
    # Use a grid of (M,)
    
    # We need to pass N_BLOCKS as constexpr
    # Since N varies, we can't easily make it constexpr without specializing
    # Let's use a different approach: a single kernel that loops over N in blocks
    
    # Actually, let's just do it with a loop inside the kernel
    # We'll write a kernel that takes BLOCK_N and loops internally
    
    @triton.jit
    def _inner_kernel(
        X, Residual, Weight, Out,
        M, N,
        stride_xm, stride_xn,
        stride_rm, stride_rn,
        stride_om, stride_on,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        m = pid

        x_ptr = X + m * stride_xm
        r_ptr = Residual + m * stride_rm
        out_ptr = Out + m * stride_om

        acc_sum_sq = 0.0
        num_blocks = tl.cdiv(N, BLOCK_N)

        for n_off in range(num_blocks):
            n_start = n_off * BLOCK_N
            cols = n_start + tl.arange(0, BLOCK_N)
            col_mask = cols < N

            x_vals = tl.load(x_ptr + cols * stride_xn, mask=col_mask, other=0.0).to(tl.float32)
            r_vals = tl.load(r_ptr + cols * stride_rn, mask=col_mask, other=0.0).to(tl.float32)
            h_vals = x_vals + r_vals
            sq = h_vals * h_vals
            acc_sum_sq += tl.sum(tl.where(col_mask, sq, 0.0), axis=0)

        mean_sq = acc_sum_sq / N
        scale = 1.0 / tl.sqrt(mean_sq + eps)

        for n_off in range(num_blocks):
            n_start = n_off * BLOCK_N
            cols = n_start + tl.arange(0, BLOCK_N)
            col_mask = cols < N

            x_vals = tl.load(x_ptr + cols * stride_xn, mask=col_mask, other=0.0).to(tl.float32)
            r_vals = tl.load(r_ptr + cols * stride_rn, mask=col_mask, other=0.0).to(tl.float32)
            h_vals = x_vals + r_vals

            w_vals = tl.load(Weight + cols, mask=col_mask, other=0.0).to(tl.float32)
            y_vals = h_vals * scale * w_vals

            tl.store(out_ptr + cols * stride_on, y_vals, mask=col_mask)

    # Choose BLOCK_N
    # For small N, use BLOCK_N = N rounded up to power of 2
    # For large N, use 1024
    if N <= 1024:
        # Find next power of 2
        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N *= 2
    else:
        BLOCK_N = 1024

    grid = (M,)
    _inner_kernel[grid](
        x, residual, weight, out,
        M, N,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1),
        out.stride(0), out.stride(1),
        1e-06,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=2,
    )
    
    return out
