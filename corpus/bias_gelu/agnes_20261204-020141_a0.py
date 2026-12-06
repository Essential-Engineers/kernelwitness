import torch
import triton
import triton.language as tl


@triton.jit
def _fused_bias_gelu_kernel(
    x_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles a block of N elements for one or more rows
    # We map a 1D index to (m, n)
    program_id = tl.program_id(0)
    # We'll use a 2D grid where dim 0 is M blocks and dim 1 is N blocks
    # But to keep it simple, let's use 1D program_id and decompose
    # Actually, let's use a 2D grid: (num_m_blocks, num_n_blocks)
    pid_m = program_id % M
    pid_n = program_id // M

    # Offset into the N dimension
    n_offset = pid_n * BLOCK_SIZE
    # Load x block: shape (BLOCK_SIZE,)
    x_block = tl.load(
        x_ptr + pid_m * stride_xm + (n_offset + tl.arange(0, BLOCK_SIZE)) * stride_xn,
        mask=(n_offset + tl.arange(0, BLOCK_SIZE) < N),
        other=0.0,
    )
    # Load bias block
    bias_block = tl.load(
        bias_ptr + n_offset + tl.arange(0, BLOCK_SIZE),
        mask=(n_offset + tl.arange(0, BLOCK_SIZE) < N),
        other=0.0,
    )

    # Compute in float32
    h = x_block.to(tl.float32) + bias_block.to(tl.float32)
    # erf approximation: use the error function
    # h / sqrt(2)
    y = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))

    # Store
    y_block = y.to(x_ptr.dtype.element_ty)
    tl.store(
        y_ptr + pid_m * stride_ym + (n_offset + tl.arange(0, BLOCK_SIZE)) * stride_yn,
        y_block,
        mask=(n_offset + tl.arange(0, BLOCK_SIZE) < N),
    )


def kernel_fn(x, bias):
    M, N = x.shape
    y = torch.empty_like(x)

    # Determine block size
    BLOCK_SIZE = min(1024, triton.next_power_of_2(N))
    # Use a 2D grid but flatten to 1D for simplicity
    num_m = M
    num_n_blocks = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_programs = num_m * num_n_blocks

    grid = (num_programs,)

    _fused_bias_gelu_kernel[grid](
        x,
        bias,
        y,
        M,
        N,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=8,
    )

    return y
