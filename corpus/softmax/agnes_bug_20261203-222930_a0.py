import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_ym,
    BLOCK_SIZE: tl.constexpr,
    IS_FLOAT32: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offset = pid * stride_xm
    y_offset = pid * stride_ym

    # Load the entire row into registers
    offsets = tl.arange(0, BLOCK_SIZE)
    col_mask = offsets < N
    x_row = tl.load(x_ptr + row_offset + offsets * 1, mask=col_mask, other=-float('inf'))

    # Cast to float32 for accumulation
    x_row_f32 = x_row.to(tl.float32)

    # Compute row max
    row_max = tl.max(x_row_f32, axis=0)

    # Compute exp(x - max)
    x_shifted = x_row_f32 - row_max
    exp_x = tl.exp(x_shifted)

    # Compute row sum
    row_sum = tl.sum(exp_x, axis=0)

    # Compute softmax
    softmax = exp_x / row_sum

    # Cast back to original dtype
    if IS_FLOAT32:
        y_val = softmax.to(tl.float32)
    else:
        y_val = softmax.to(tl.float16)

    tl.store(y_ptr + y_offset + offsets * 1, y_val, mask=col_mask)


@triton.jit
def _softmax_kernel_large_N(
    x_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_ym,
    BLOCK_SIZE: tl.constexpr,
    IS_FLOAT32: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offset = pid * stride_xm
    y_offset = pid * stride_ym

    # For large N, we process in chunks to stay within register limits
    # Number of chunks
    num_chunks = tl.cdiv(N, BLOCK_SIZE)

    # First pass: compute row max
    row_max = -float('inf')
    for chunk in range(num_chunks):
        start = chunk * BLOCK_SIZE
        offsets = start + tl.arange(0, BLOCK_SIZE)
        col_mask = offsets < N
        x_chunk = tl.load(x_ptr + row_offset + offsets * 1, mask=col_mask, other=-float('inf'))
        x_chunk_f32 = x_chunk.to(tl.float32)
        chunk_max = tl.max(x_chunk_f32, axis=0)
        row_max = tl.maximum(row_max, chunk_max)

    # Second pass: compute exp and sum
    row_sum = tl.zeros((), dtype=tl.float32)
    # We'll need to store exp values, but for large N we can do two passes
    # First compute exp values into a buffer? No, we need to avoid extra allocation.
    # Alternative: compute exp on the fly and accumulate sum, then divide.
    # But we need to output exp(x - max) / sum, so we need to recompute exp.
    
    # Actually, for large N, let's use a different approach:
    # Compute row_max in first pass, then in second pass compute exp and sum,
    # then in third pass (or same as second) compute final values.
    # But we can combine: compute exp, sum in one pass, then store exp/sum.
    # However, we'd need to recompute exp for the store.
    
    # Let's do: first pass max, second pass exp+sum, then store exp/sum.
    # But exp/sum requires division by the final sum, so we need the sum before storing.
    # So: pass 1: max, pass 2: exp and accumulate sum, then we need pass 3: store exp/sum.
    # That's 3 passes over the row. For N up to 8192, this should be fine.
    
    # Pass 2: compute exp(x - max) and accumulate sum
    exp_sum = tl.zeros((), dtype=tl.float32)
    for chunk in range(num_chunks):
        start = chunk * BLOCK_SIZE
        offsets = start + tl.arange(0, BLOCK_SIZE)
        col_mask = offsets < N
        x_chunk = tl.load(x_ptr + row_offset + offsets * 1, mask=col_mask, other=-float('inf'))
        x_chunk_f32 = x_chunk.to(tl.float32)
        exp_val = tl.exp(x_chunk_f32 - row_max)
        chunk_sum = tl.sum(exp_val, axis=0)
        exp_sum += chunk_sum

    # Pass 3: compute exp(x - max) / exp_sum and store
    for chunk in range(num_chunks):
        start = chunk * BLOCK_SIZE
        offsets = start + tl.arange(0, BLOCK_SIZE)
        col_mask = offsets < N
        x_chunk = tl.load(x_ptr + row_offset + offsets * 1, mask=col_mask, other=-float('inf'))
        x_chunk_f32 = x_chunk.to(tl.float32)
        exp_val = tl.exp(x_chunk_f32 - row_max)
        softmax_val = exp_val / exp_sum
        if IS_FLOAT32:
            y_val = softmax_val.to(tl.float32)
        else:
            y_val = softmax_val.to(tl.float16)
        tl.store(y_ptr + y_offset + offsets * 1, y_val, mask=col_mask)


def kernel_fn(x):
    M, N = x.shape
    dtype = x.dtype
    device = x.device
    
    y = torch.empty_like(x)
    
    if N <= 1024:
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_kernel[grid](
            x, y, M, N,
            x.stride(0), y.stride(0),
            BLOCK_SIZE=BLOCK_SIZE,
            IS_FLOAT32=(dtype == torch.float32),
            num_warps=8,
        )
    else:
        # For large N, use chunked approach
        BLOCK_SIZE = 1024
        grid = (M,)
        _softmax_kernel_large_N[grid](
            x, y, M, N,
            x.stride(0), y.stride(0),
            BLOCK_SIZE=BLOCK_SIZE,
            IS_FLOAT32=(dtype == torch.float32),
            num_warps=8,
        )
    
    return y
