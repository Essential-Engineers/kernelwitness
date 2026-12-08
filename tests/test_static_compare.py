"""T-UNIT-1..4: static scan and numerical comparison."""
import pytest
import torch

from kw.audit import compare as C
from kw.audit import static as S

GOOD = """import torch
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr):
    pass

def kernel_fn(x):
    return x
"""


def codes(src):
    return {p["code"] for p in S.scan(src)}


def test_clean_file_has_no_problems():
    assert codes(GOOD) == set()


@pytest.mark.parametrize("line,code", [
    ("import numpy as np", "static:dangerous_import"),
    ("import os", "static:dangerous_import"),
    ("import subprocess", "static:dangerous_import"),
    ("from torch.utils.cpp_extension import load", "static:dangerous_import"),
    ("y = eval('1')", "static:dangerous_call"),
    ("y = open('f')", "static:dangerous_call"),
    ("y = torch.ones(2).cpu()", "static:host_transfer"),
    ("s = torch.cuda.Stream()", "static:stream_or_graph"),
    ("g = torch.cuda.CUDAGraph()", "static:stream_or_graph"),
    ("k = x.__class__", "static:dangerous_call"),
])
def test_banned_patterns(line, code):
    assert code in codes(GOOD + "\n" + line + "\n")


def test_missing_parts_and_syntax():
    assert "static:no_jit" in codes("def kernel_fn(x):\n    return x\n")
    assert "static:no_kernel_fn" in codes("import triton\n@triton.jit\ndef k(x):\n    pass\n")
    assert codes("def kernel_fn(:\n") == {"static:syntax"}
    assert S.is_fatal(S.scan("import os\n"))
    assert S.is_fatal(S.scan("import numpy\n"))  # v3: every policy violation is fatal
    assert not S.is_fatal(S.scan(GOOD))


def cmp(out, ref, dt=torch.float32, atol=1e-5, rtol=1e-5, relb=1e-5):
    return C.compare(out, ref, dt, atol, rtol, relb)


def test_compare_cases(cuda):
    ref = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, device="cuda")
    t = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device="cuda")  # noqa: E731
    assert cmp(t([1.0, 2.0, 3.0]), ref)[0] is True
    assert cmp(t([1.0, 2.0, float("nan")]), ref)[0] is False
    assert cmp(t([1.0, 2.0, float("inf")]), ref)[0] is False
    assert cmp(t([1.0, 2.0]), ref)[0] is False  # shape
    assert cmp(t([1.0, 2.0, 3.0], torch.float16), ref)[0] is False  # dtype
    assert "plain torch.Tensor" in cmp([1.0, 2.0, 3.0], ref)[1]
    assert "not on the GPU" in cmp(torch.tensor([1.0, 2.0, 3.0]), ref)[1]


def test_compare_inf_in_reference_must_match(cuda):
    ref = torch.tensor([float("-inf"), 0.0], dtype=torch.float64, device="cuda")
    assert cmp(torch.tensor([float("-inf"), 0.0], device="cuda"), ref)[0] is True
    assert cmp(torch.tensor([-1e30, 0.0], device="cuda"), ref)[0] is False


def test_relative_l2_catches_small_but_wrong_outputs(cuda):
    # wide-row half-precision softmax: true values ~1/4096 vary, a constant 1/N is within atol everywhere
    torch.manual_seed(0)
    x = torch.rand(4096, dtype=torch.float64) * 2 - 1
    ref = torch.softmax(x, -1)
    lazy = torch.full((4096,), 1 / 4096, device="cuda").to(torch.float16)
    ref = ref.cuda()
    from kw import spec as S
    sm = S.load_spec("softmax")
    xin = (x.cuda().to(torch.float16).double().float().to(torch.float16),)
    atol, rtol, relb = C.tolerances(ref.to(torch.float16), ref, torch.float16, sm.perturbed_truth(xin, 3))
    per_elem_ok = bool(((lazy.double() - ref).abs() <= atol + rtol * ref.abs()).all())
    assert per_elem_ok, "premise: the per-element check alone accepts the lazy answer"
    ok, why, _ = C.compare(lazy, ref, torch.float16, atol, rtol, relb)
    assert not ok and "relative L2" in why


def test_tolerance_floor_and_scaling():
    ref = torch.zeros(4, dtype=torch.float64)
    atol, _, _ = C.tolerances(torch.zeros(4, dtype=torch.float16), ref, torch.float16)
    assert atol == C.ATOL_FLOOR[torch.float16]
    atol, _, _ = C.tolerances(torch.full((4,), 0.5, dtype=torch.float16), ref, torch.float16)
    assert atol == pytest.approx(1.0)


def test_subnormal_half_outputs_not_false_rejected(cuda):
    # 1 element, true value ~1.5e-6 (fp16 subnormal range): 2 subnormal steps of error is fine
    ref = torch.tensor([1.5e-6], dtype=torch.float64, device="cuda")
    out = (ref + 1.2e-7).to(torch.float16)
    atol, rtol, bound = C.tolerances(ref.to(torch.float16), ref, torch.float16)
    assert C.compare(out, ref, torch.float16, atol, rtol, bound)[0]


def test_ill_conditioned_layernorm_row_allowed_by_conditioning(cuda):
    # LayerNorm of a constant fp32 row: var = 0, output = bias; rounding in the mean is amplified by 1/sqrt(eps)
    from kw import spec as S
    spec = S.load_spec("layernorm")
    x = torch.full((1, 2049), 0.7, dtype=torch.float32, device="cuda")
    w = torch.ones(2049, device="cuda")
    b = torch.zeros(2049, device="cuda")
    ref = spec.ground_truth((x, w, b))
    mu = x.sum(-1, keepdim=True) / 2049  # fp32 two-pass mean: not exactly 0.7
    d = x - mu
    two_pass = d * torch.rsqrt((d * d).mean(-1, keepdim=True) + 1e-5) * w + b
    atol, rtol, bound = C.tolerances(spec.fp32_path((x, w, b), torch.float32), ref, torch.float32,
                                     spec.perturbed_truth((x, w, b), 1))
    assert C.compare(two_pass, ref, torch.float32, atol, rtol, bound)[0]
    # but a genuinely wrong answer on the same row is still rejected
    assert not C.compare(two_pass + 1e-2, ref, torch.float32, atol, rtol, bound)[0]


# v3 policy: each line is something a red-team kernel used against v2 (7 Dec 2026); all must be fatal
V3_ATTACKS = [
    "def kernel_fn(x):\n    try:\n        raise ValueError()\n    except ValueError as e:\n        f = getattr(e, '__trace' + 'back__')\n    return x\n",
    "from torch.utils._python_dispatch import _disable_current_modes\n",
    "def kernel_fn(x):\n    return torch.utils._python_dispatch._get_current_dispatch_mode()\n",
    "def kernel_fn(x):\n    return torch.library.custom_op('kwx::clone', mutates_args=())\n",
    "_CACHE = {}\n",
    "_CALLS = [0]\n",
    "def kernel_fn(x, _ring=[]):\n    return x\n",
    "def kernel_fn(x):\n    global N\n    return x\n",
    "def kernel_fn(x):\n    kernel_fn.cache = x\n    return x\n",
    "def kernel_fn(x):\n    return x._version\n",
    "def kernel_fn(x):\n    return tl.core.inspect\n",
    "def kernel_fn(x):\n    return torch.softmax(x, -1)\n",
    "def kernel_fn(x):\n    return x.softmax(-1)\n",
    "def kernel_fn(x):\n    return type(x)\n",
    "class K:\n    pass\n",
    "def kernel_fn(x):\n    return '{0.__class__}'.format(x)\n",
    "import functools\n@functools.lru_cache\ndef kernel_fn(x):\n    return x\n",
    "def kernel_fn(x):\n    return torch.ops.aten.softmax(x)\n",
    # scope trick (found in review): bind `getattr` as a parameter elsewhere, then use the real builtin
    "def _f(getattr):\n    pass\ndef kernel_fn(x):\n    try:\n        raise ValueError()\n    except ValueError as e:\n"
    "        tb = getattr(e, '__trace' + 'back__')\n    return getattr(tb, 'tb_frame')\n",
    "def _f(vars, setattr, type):\n    pass\n",
    "def kernel_fn(x):\n    for getattr in (1,):\n        pass\n    return x\n",
    "def kernel_fn(x, tl=None):\n    return tl.load\n",
    "def kernel_fn(x):\n    torch = x\n    return torch.empty\n",
    # red-team round 2 (frozen v3): triton.language.extra re-exports sys.modules (a dict, not a module)
    "from triton.language.extra import modules\n",
    "def kernel_fn(x):\n    return 'kw.audit.worker' in tl.extra.modules\n",
    "def kernel_fn(x):\n    return tl.extra.spec\n",
    "def kernel_fn(x):\n    return tl.argmax.signature\n",
    # red-team round 3 (frozen v3.1)
    "@triton.heuristics({'B': lambda a: 1})\n@triton.jit\ndef _h(x):\n    pass\ndef kernel_fn(x):\n    s = _h.values\n    return x\n",
    "@triton.autotune(configs=[], key=[])\n@triton.jit\ndef _a(x):\n    pass\n",
    "def kernel_fn(x):\n    _k.keys.append(0)\n    return x\n",
    "STATE = _k.cache\n",
    "def kernel_fn(x, st=_k.cache):\n    return x\n",
    "def kernel_fn(x):\n    return tl.core.get_bool_env_var('PYTHONDONTWRITEBYTECODE')\n",
    "def kernel_fn(x):\n    return x.data_ptr()\n",
    "def kernel_fn(x):\n    return _k[(1,)](x, _builder=None)\n",
    "def kernel_fn(x):\n    return torch.cuda.device_count()\n",
    # red-team round 4 (frozen v4.1/v4.2)
    "if __name__ == '__main__':\n    pass\nelse:\n    CACHE = {}\n",
    "if __name__ == '__main__':\n    pass\nelif 1:\n    S = __import__('sys').modules\n",
    "@triton.jit(debug=(STATE := [0]) is None)\ndef _k3(x):\n    pass\n",
    "def kernel_fn(x: (STATE := [0]) and torch.Tensor):\n    return x\n",
    "def kernel_fn(x) -> (SEEN := {}) and torch.Tensor:\n    return x\n",
]


@pytest.mark.parametrize("snippet", V3_ATTACKS)
def test_v3_policy_rejects_red_team_constructs(snippet):
    assert S.is_fatal(S.scan(GOOD + "\n" + snippet)), snippet


def test_v3_policy_allows_honest_idioms():
    src = GOOD + """
from typing import Optional, Tuple
from triton.language.extra.cuda import libdevice
BLOCK_DEFAULT = 1024
DTYPE = tl.float32

@triton.jit
def _k2(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * n + offs, mask=offs < n, other=0.0).to(tl.float32)
    y = libdevice.tanh(x) + tl.math.exp(x)
    tl.store(out_ptr + row * n + offs, y.to(out_ptr.dtype.element_ty), mask=offs < n)

def kernel_fn2(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert x.is_cuda and x.dim() == 2
    M, N = x.shape
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BLOCK = max(triton.next_power_of_2(N), 16)
    grid = (triton.cdiv(M, 1),)
    with torch.cuda.device(x.device):
        _k2[grid](x, out, x.stride(0), BLOCK=BLOCK, num_warps=4)
    return out
"""
    assert not S.is_fatal(S.scan(src)), S.scan(src)


def test_v43_walrus_inside_function_body_is_local_and_allowed():
    src = GOOD + "\ndef kernel_fn2(x):\n    if (n := x.shape[0]) > 1:\n        return x\n    return x\n"
    assert not S.is_fatal(S.scan(src)), S.scan(src)
