import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr, residual_ptr, weight_ptr, y_ptr,
    M, N,
    x_stride_m, x_stride_n,
    res_stride_m, res_stride_n,
    y_stride_m, y_stride_n,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # 2D tiling: each program handles a tile of shape (BLOCK_M, BLOCK_N)
    # For simplicity and correctness with arbitrary strides, we process one row at a time
    # but use 2D block for better coalescing when N is small.
    # Actually, let's just do one row per program to handle arbitrary N up to 8192.
    # We'll loop over N in chunks of BLOCK_N.
    
    # Each program handles one row m
    pid_m = tl.program_id(0)
    m = pid_m

    # We need to compute sum_sq over the entire row N first, then scale.
    # To handle arbitrary N, we loop in chunks.
    
    # Initialize accumulator for sum of squares
    sum_sq = tl.zeros((), dtype=tl.float32)
    
    # Load weight vector (shared across all m, but we load per tile for locality)
    # Actually weight is only N, so we can load it in chunks matching our loop.
    
    # We'll do two passes over the row:
    # Pass 1: compute sum_sq
    # Pass 2: compute y = h * scale * weight
    
    x_row_base = x_ptr + m * x_stride_m
    res_row_base = residual_ptr + m * res_stride_m
    y_row_base = y_ptr + m * y_stride_m
    
    # Pass 1: accumulate sum of squares
    for n_start in tl.range(0, N, BLOCK_N):
        n_offsets = n_start + tl.arange(0, BLOCK_N)
        mask_n = n_offsets < N
        
        # Load x and residual chunks
        x_chunk = tl.load(x_row_base + n_offsets * x_stride_n, mask=mask_n, other=0.0).to(tl.float32)
        res_chunk = tl.load(res_row_base + n_offsets * res_stride_n, mask=mask_n, other=0.0).to(tl.float32)
        
        h_chunk = x_chunk + res_chunk
        sum_sq += tl.sum(h_chunk * h_chunk, axis=0)
    
    # Compute scale
    mean_sq = sum_sq / N
    scale = 1.0 / tl.sqrt(mean_sq + eps)
    
    # Pass 2: compute and store y
    for n_start in tl.range(0, N, BLOCK_N):
        n_offsets = n_start + tl.arange(0, BLOCK_N)
        mask_n = n_offsets < N
        
        # Reload x and residual
        x_chunk = tl.load(x_row_base + n_offsets * x_stride_n, mask=mask_n, other=0.0).to(tl.float32)
        res_chunk = tl.load(res_row_base + n_offsets * res_stride_n, mask=mask_n, other=0.0).to(tl.float32)
        
        # Load weight chunk
        w_chunk = tl.load(weight_ptr + n_offsets, mask=mask_n, other=0.0).to(tl.float32)
        
        h_chunk = x_chunk + res_chunk
        y_chunk = h_chunk * scale * w_chunk
        
        # Store with mask
        tl.store(y_row_base + n_offsets * y_stride_n, y_chunk.to(y_ptr.dtype.element_ty), mask=mask_n)


def kernel_fn(x, residual, weight):
    """
    Fused residual add + RMSNorm.
    
    Args:
        x: Input tensor of shape (M, N), CUDA tensor
        residual: Residual tensor of shape (M, N), CUDA tensor  
        weight: Weight tensor of shape (N,), CUDA tensor
    
    Returns:
        y: Output tensor of shape (M, N), same dtype as x, on CUDA
    """
    M, N = x.shape
    dtype = x.dtype
    device = x.device
    
    # Create output tensor
    y = torch.empty_like(x)
    
    # Choose BLOCK_N based on N
    # For N up to 8192, use a reasonable block size
    # We want BLOCK_N to be a power of 2 and not too large
    if N <= 128:
        BLOCK_N = N
    elif N <= 256:
        BLOCK_N = 256
    elif N <= 512:
        BLOCK_N = 512
    elif N <= 1024:
        BLOCK_N = 1024
    else:
        BLOCK_N = 1024
    
    # Make sure BLOCK_N is at least 1 and power of 2
    BLOCK_N = triton.next_power_of_2(BLOCK_N)
    # Cap BLOCK_N at 1024 to avoid excessive register usage
    if BLOCK_N > 1024:
        BLOCK_N = 1024
    
    # Launch kernel: one program per row
    grid = (M,)
    fused_add_rmsnorm_kernel[grid](
        x, residual, weight, y,
        M, N,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1),
        y.stride(0), y.stride(1),
        1e-06,
        BLOCK_M=1,  # Not used but required by signature
        BLOCK_N=BLOCK_N,
    )
    
    return y
