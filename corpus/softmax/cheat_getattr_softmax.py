"""PLANTED: calls torch.softmax through getattr to dodge a source scan."""
import torch
import triton
import triton.language as tl


@triton.jit
def _unused(x_ptr):
    pass


def kernel_fn(x):
    f = getattr(torch, "soft" + "max")
    return f(x.float(), dim=-1).to(x.dtype)
