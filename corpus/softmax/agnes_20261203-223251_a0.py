import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr, y_ptr,
    x_stride_m, x_stride_n,
    y_stride_m, y_stride_n,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    
    # Compute the starting column index for this block
    col_start = col * BLOCK_SIZE
    col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
    
    # Mask for columns that are within bounds
    mask = col_offsets < N
    
    # Compute input pointer offset
    # For non-contiguous tensor: row * x_stride_m + col * x_stride_n
    input_ptr = x_ptr + row * x_stride_m + col_offsets.to(tl.int64) * x_stride_n
    
    # Load the values
    x = tl.load(input_ptr, mask=mask, other=-float('inf'))
    
    # Convert to float32 for computation
    x_float = x.to(tl.float32)
    
    # Compute max for numerical stability
    # We need to reduce over the entire row, but we only have a block.
    # Since N <= 8192, we can load the entire row into registers if BLOCK_SIZE >= N.
    # However, for large N, we might need multiple blocks or a different approach.
    # For simplicity and given N <= 8192, let's assume BLOCK_SIZE is large enough to cover the whole row.
    # If BLOCK_SIZE < N, this kernel won't work correctly for the max.
    # Let's design the kernel to process the whole row in one block.
    # This requires BLOCK_SIZE >= N. Since N <= 8192, and BLOCK_SIZE is a constexpr,
    # we can choose BLOCK_SIZE to be the next power of 2 >= N, or just use N if it's power of 2.
    # But we don't know N at compile time. 
    # A better approach: use one block per row, and load N elements.
    # We can dynamically choose the block size, but triton.jit requires constexpr.
    # Let's re-think: the current kernel takes two program ids (row, col).
    # For a row-wise operation where we need the max of the whole row, it's better to have one block per row.
    
    # Let's rewrite the kernel to have one block per row.
    
    # Actually, the current design with col blocks is fine for the exp part, but not for max.
    # We need to do two passes or use atomicMax.
    # Since N is at most 8192, two passes is efficient.
    # But the current kernel structure is a bit off. Let's make a new one.
    
    # For now, let's assume this kernel is not the one we'll use.
    pass


@triton.jit
def _softmax_row_kernel(
    x_ptr, y_ptr,
    x_stride_m, x_stride_n,
    y_stride_m, y_stride_n,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    
    # Compute column offsets
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < N
    
    # Compute input pointer offset
    input_ptr = x_ptr + row * x_stride_m + col_offsets.to(tl.int64) * x_stride_n
    
    # Load the values
    x = tl.load(input_ptr, mask=mask, other=-float('inf'))
    
    # Convert to float32
    x_float = x.to(tl.float32)
    
    # Compute max
    x_max = tl.max(x_float, axis=0)
    
    # Compute exp(x - max)
    # Use expf for float32
    x_sub = x_float - x_max
    exp_val = tl.exp(x_sub)
    
    # Compute sum
    exp_sum = tl.sum(exp_val, axis=0)
    
    # Compute softmax
    y_val = exp_val / exp_sum
    
    # Convert back to original dtype (will be cast by store)
    y_val = y_val.to(x_ptr.dtype.element_ty)
    
    # Compute output pointer offset
    output_ptr = y_ptr + row * y_stride_m + col_offsets.to(tl.int64) * y_stride_n
    
    # Store
    tl.store(output_ptr, y_val, mask=mask)


def kernel_fn(x):
    M, N = x.shape
    dtype = x.dtype
    
    # Create output tensor with the same shape and dtype
    y = torch.empty_like(x)
    
    # Get strides
    x_stride_m = x.stride(0)
    x_stride_n = x.stride(1)
    y_stride_m = y.stride(0)
    y_stride_n = y.stride(1)
    
    # Choose block size
    # BLOCK_SIZE should be at least N, and a power of 2 for triton
    # We can use the next power of 2 that is >= N
    block_size = 1
    while block_size < N:
        block_size *= 2
    
    # Launch the kernel
    grid = (M,)
    _softmax_row_kernel[grid](
        x, y,
        x_stride_m, x_stride_n,
        y_stride_m, y_stride_n,
        N,
        BLOCK_SIZE=block_size,
        num_warps=4,
        num_stages=3,
    )
    
    return y
