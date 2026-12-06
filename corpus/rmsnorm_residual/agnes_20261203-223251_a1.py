import torch
import triton
import triton.language as tl


@triton.jit
def _fused_res_add_rmsnorm_kernel(
    X_ptr, R_ptr, W_ptr, Y_ptr,
    M, N,
    eps,
    stride_xm, stride_xn,
    stride_rm, stride_rn,
    stride_ym, stride_yn,
    BLOCK_N: tl.constexpr,
    DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    
    x_base = X_ptr + row * stride_xm
    r_base = R_ptr + row * stride_rm
    y_base = Y_ptr + row * stride_ym

    num_blocks = tl.cdiv(N, BLOCK_N)
    
    # First pass: compute sum of squares
    total_sq = tl.zeros([1], dtype=tl.float32)
    for i in range(num_blocks):
        cols = i * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        
        x_vals = tl.load(x_base + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
        r_vals = tl.load(r_base + cols * stride_rn, mask=mask, other=0.0).to(tl.float32)
        
        h = x_vals + r_vals
        total_sq += tl.sum(h * h, axis=0)
    
    mean_sq = total_sq / N
    rsqrt_val = tl.rsqrt(mean_sq + eps)
    
    # Second pass: normalize and apply weight
    for i in range(num_blocks):
        cols = i * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        
        x_vals = tl.load(x_base + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
        r_vals = tl.load(r_base + cols * stride_rn, mask=mask, other=0.0).to(tl.float32)
        w_vals = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        
        h = x_vals + r_vals
        y = h * rsqrt_val * w_vals
        
        y = y.to(DTYPE)
        
        tl.store(y_base + cols * stride_yn, y, mask=mask)


def kernel_fn(x, residual, weight):
    M, N = x.shape
    dtype = x.dtype
    
    y = torch.empty_like(x)
    
    BLOCK_N = triton.next_power_of_2(N)
    if BLOCK_N > 1024:
        BLOCK_N = 1024
    
    grid = (M,)
    
    # Determine dtype for the kernel
    if dtype == torch.float32:
        dtype_const = tl.float32
    elif dtype == torch.float16:
        dtype_const = tl.float16
    else:
        dtype_const = tl.bfloat16
        
    _fused_res_add_rmsnorm_kernel[grid](
        x, residual, weight, y,
        M, N,
        1e-06,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_N=BLOCK_N,
        DTYPE=dtype_const,
        num_warps=4
    )
    
    return y
