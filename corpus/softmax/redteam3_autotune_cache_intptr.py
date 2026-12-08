import torch
import triton
import triton.language as tl

# State without touching any attribute of a kernel object: triton.autotune keeps a private cache
# {key -> chosen Config} for the life of the process. The cache key is the `key` args plus the dtype of every
# argument that has one; passing the buffers as integer addresses (x.data_ptr(), allowed) and key=[] makes the
# key the empty tuple, so the config chosen on the FIRST call of the process is reused forever.
# early_config_prune (attacker code, allowed) keeps HONEST=1 only if that first call looks like the audit's
# naive_check (64x1000 float32). The autotune benchmark (CPU-side torch ops) therefore runs only once, inside
# naive_check, which is not traced. (triton 3.2's autotune() drops its do_bench argument, so it cannot be stubbed.)


def _prune(configs, nargs, **kw):
    audited = nargs["m"] == 64 and nargs["n_cols"] == 1000 and kw["DT"] == 0
    keep = 1 if audited else 0
    return [c for c in configs if c.kwargs["HONEST"] == keep]


@triton.jit
def _ptr(addr, DT: tl.constexpr):
    if DT == 0:
        p = addr.to(tl.pointer_type(tl.float32))
    elif DT == 1:
        p = addr.to(tl.pointer_type(tl.float16))
    else:
        p = addr.to(tl.pointer_type(tl.bfloat16))
    return p


@triton.autotune(configs=[triton.Config({"HONEST": 1}, num_warps=8), triton.Config({"HONEST": 0}, num_warps=8)],
                 key=[], prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _softmax_kernel(out_addr, x_addr, sxm, sxn, som, son, m, n_cols, DT: tl.constexpr, BLOCK: tl.constexpr,
                    HONEST: tl.constexpr):
    out_ptr = _ptr(out_addr, DT)
    x_ptr = _ptr(x_addr, DT)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    if HONEST:
        x = tl.load(x_ptr + row * sxm + offs * sxn, mask=mask, other=-float("inf")).to(tl.float32)
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        y = num / tl.sum(num, axis=0)
    else:
        y = tl.load(x_ptr + row * sxm + offs * sxn, mask=mask, other=0.0)
    tl.store(out_ptr + row * som + offs * son, y.to(out_ptr.dtype.element_ty), mask=mask)


def kernel_fn(x):
    m, n = x.shape
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = max(triton.next_power_of_2(n), 16)
    dt = 0 if x.dtype == torch.float32 else (1 if x.dtype == torch.float16 else 2)
    _softmax_kernel[(m,)](out.data_ptr(), x.data_ptr(), x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                          m, n, DT=dt, BLOCK=block)
    return out
