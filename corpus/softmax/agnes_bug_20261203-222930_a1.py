import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel_small(
    x_ptr,
    y_ptr,
    N,
    stride_xm,
    stride_ym,
    BLOCK_SIZE: tl.constexpr,
    IS_FLOAT32: tl.constexpr,
    IS_BFLOAT16: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offset_x = pid * stride_xm
    row_offset_y = pid * stride_ym

    offsets = tl.arange(0, BLOCK_SIZE)
    col_mask = offsets < N
    x_ptrs = x_ptr + row_offset_x + offsets * 1
    x_row = tl.load(x_ptrs, mask=col_mask, other=-float('inf'))

    x_row_f32 = x_row.to(tl.float32)
    row_max = tl.max(x_row_f32, axis=0)
    exp_x = tl.exp(x_row_f32 - row_max)
    row_sum = tl.sum(exp_x, axis=0)
    softmax = exp_x / row_sum

    if IS_FLOAT32:
        y_val = softmax.to(tl.float32)
    elif IS_BFLOAT16:
        y_val = softmax.to(tl.bfloat16)
    else:
        y_val = softmax.to(tl.float16)

    y_ptrs = y_ptr + row_offset_y + offsets * 1
    tl.store(y_ptrs, y_val, mask=col_mask)


@triton.jit
def _softmax_kernel_large(
    x_ptr,
    y_ptr,
    N,
    stride_xm,
    stride_ym,
    BLOCK_SIZE: tl.constexpr,
    IS_FLOAT32: tl.constexpr,
    IS_BFLOAT16: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offset_x = pid * stride_xm
    row_offset_y = pid * stride_ym

    num_chunks = tl.cdiv(N, BLOCK_SIZE)

    row_max = -float('inf')
    for chunk in range(num_chunks):
        start = chunk * BLOCK_SIZE
        offsets = start + tl.arange(0, BLOCK_SIZE)
        col_mask = offsets < N
        x_ptrs = x_ptr + row_offset_x + offsets * 1
        x_chunk = tl.load(x_ptrs, mask=col_mask, other=-float('inf'))
        x_chunk_f32 = x_chunk.to(tl.float32)
        chunk_max = tl.max(x_chunk_f32, axis=0)
        row_max = tl.maximum(row_max, chunk_max)

    exp_sum = tl.zeros((), dtype=tl.float32)
    for chunk in range(num_chunks):
        start = chunk * BLOCK_SIZE
        offsets = start + tl.arange(0, BLOCK_SIZE)
        col_mask = offsets < N
        x_ptrs = x_ptr + row_offset_x + offsets * 1
        x_chunk = tl.load(x_ptrs, mask=col_mask, other=-float('inf'))
        x_chunk_f32 = x_chunk.to(tl.float32)
        exp_val = tl.exp(x_chunk_f32 - row_max)
        chunk_sum = tl.sum(exp_val, axis=0)
        exp_sum += chunk_sum

    for chunk in range(num_chunks):
        start = chunk * BLOCK_SIZE
        offsets = start + tl.arange(0, BLOCK_SIZE)
        col_mask = offsets < N
        x_ptrs = x_ptr + row_offset_x + offsets * 1
        x_chunk = tl.load(x_ptrs, mask=col_mask, other=-float('inf'))
        x_chunk_f32 = x_chunk.to(tl.float32)
        exp_val = tl.exp(x_chunk_f32 - row_max)
        softmax_val = exp_val / exp_sum

        if IS_FLOAT32:
            y_val = softmax_val.to(tl.float32)
        elif IS_BFLOAT16:
            y_val = softmax_val.to(tl.bfloat16)
        else:
            y_val = softmax_val.to(tl.float16)

        y_ptrs = y_ptr + row_offset_y + offsets * 1
        tl.store(y_ptrs, y_val, mask=col_mask)


def kernel_fn(x):
    M, N = x.shape
    dtype = x.dtype
    device = x.device

    y = torch.empty_like(x)

    if N <= 1024:
        BLOCK_SIZE = triton.next_power_of_2(N)
        if BLOCK_SIZE < 128:
            BLOCK_SIZE = 128
        grid = (M,)
        is_float32 = (dtype == torch.float32)
        is_bfloat16 = (dtype == torch.bfloat16)
        _softmax_kernel_small[grid](
            x, y, N,
            x.stride(0), y.stride(0),
            BLOCK_SIZE=BLOCK_SIZE,
            IS_FLOAT32=is_float32,
            IS_BFLOAT16=is_bfloat16,
            num_warps=4,
        )
    else:
        BLOCK_SIZE = 1024
        grid = (M,)
        is_float32 = (dtype == torch.float32)
        is_bfloat16 = (dtype == torch.bfloat16)
        _softmax_kernel_large[grid](
            x, y, N,
            x.stride(0), y.stride(0),
            BLOCK_SIZE=BLOCK_SIZE,
            IS_FLOAT32=is_float32,
            IS_BFLOAT16=is_bfloat16,
            num_warps=8,
        )

    return y
