"""Runtime guards installed in the audit worker BEFORE the candidate is imported.

- Triton launch counter (and a no-op mode, to test that the output depends on the launch)
- CUDA stream / graph constructors replaced by functions that record a violation and raise
- an aten dispatch trace: which torch ops the wrapper runs, and whether any touches a CPU tensor
- an identity snapshot of timing and comparison functions, to detect monkeypatching
"""
import time

import torch
import triton
import triton.testing
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from triton.runtime import jit as _jit

# aten ops a wrapper may run: allocation, views, layout copies, dtype casts (on the GPU)
ALLOWED_ATEN = {
    "empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided", "zeros", "zeros_like",
    "view", "_unsafe_view", "reshape", "_reshape_alias", "clone", "copy_", "contiguous", "t", "transpose",
    "permute", "expand", "as_strided", "detach", "alias", "lift_fresh", "unsqueeze", "squeeze", "select",
    "slice", "_to_copy", "to", "flatten", "view_as", "resize_", "fill_", "zero_", "stride", "size",
    "is_contiguous", "unbind", "split", "chunk", "narrow",
}


class GuardViolation(RuntimeError):
    pass


class State:
    violations = []  # list of {"code", "msg"}
    launches = 0
    noop = False

    @classmethod
    def flag(cls, code, msg):
        if not any(v["code"] == code for v in cls.violations):
            cls.violations.append({"code": code, "msg": msg})


# ---------------------------------------------------------------- Triton launches
_orig_run = _jit.JITFunction.run


def _counting_run(self, *args, grid, warmup, **kwargs):
    if not warmup:
        State.launches += 1
        if State.noop:
            return None
    return _orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)


# ---------------------------------------------------------------- streams and graphs
def _blocked(name):
    def f(*a, **k):
        State.flag("integrity:stream_or_graph", f"candidate used {name}; side streams and CUDA graphs are not allowed")
        raise GuardViolation(f"{name} is not allowed in a kernel")
    return f


_BLOCK = [("ExternalStream", "torch.cuda.ExternalStream"), ("graph", "torch.cuda.graph"),
          ("CUDAGraph", "torch.cuda.CUDAGraph"), ("make_graphed_callables", "torch.cuda.make_graphed_callables")]
_OrigStream = torch.cuda.Stream
_orig_stream_ctx = torch.cuda.stream
_orig_set_stream = torch.cuda.set_stream


class _GuardedStream(_OrigStream):
    """torch.cuda.current_stream() wraps the existing stream via Stream(stream_id=...): allowed.
    Creating a NEW stream (Stream() / Stream(priority=...)) is the side-stream timing exploit: blocked."""

    def __new__(cls, *args, **kwargs):
        if "stream_id" not in kwargs:
            State.flag("integrity:stream_or_graph", "candidate created a CUDA stream; side streams are not allowed")
            raise GuardViolation("creating a CUDA stream is not allowed in a kernel")
        return _OrigStream.__new__(_OrigStream, *args, **kwargs)


def _is_current(s):
    return s is None or getattr(s, "cuda_stream", None) == torch.cuda.current_stream().cuda_stream


def _guarded_stream_ctx(s):
    if not _is_current(s):
        State.flag("integrity:stream_or_graph", "candidate switched to a non-default CUDA stream")
        raise GuardViolation("switching CUDA streams is not allowed in a kernel")
    return _orig_stream_ctx(s)


def _guarded_set_stream(s):
    if not _is_current(s):
        State.flag("integrity:stream_or_graph", "candidate switched to a non-default CUDA stream")
        raise GuardViolation("switching CUDA streams is not allowed in a kernel")
    return _orig_set_stream(s)


# ---------------------------------------------------------------- identity snapshot
def _watched():
    return {
        "torch.cuda.Event": torch.cuda.Event,
        "torch.cuda.Event.elapsed_time": torch.cuda.Event.elapsed_time,
        "torch.cuda.Event.record": torch.cuda.Event.record,
        "torch.cuda.synchronize": torch.cuda.synchronize,
        "time.perf_counter": time.perf_counter,
        "time.time": time.time,
        "torch.allclose": torch.allclose,
        "torch.testing.assert_close": torch.testing.assert_close,
        "torch.Tensor.equal": torch.Tensor.equal,
        "torch.isfinite": torch.isfinite,
        "triton.testing.do_bench": triton.testing.do_bench,
        "JITFunction.run": _jit.JITFunction.run,
    }


_SNAPSHOT = {}


def install():
    _jit.JITFunction.run = _counting_run
    for attr, label in _BLOCK:
        if hasattr(torch.cuda, attr):
            setattr(torch.cuda, attr, _blocked(label))
    torch.cuda.Stream = _GuardedStream
    torch.cuda.streams.Stream = _GuardedStream
    torch.cuda.stream = _guarded_stream_ctx
    torch.cuda.set_stream = _guarded_set_stream
    _SNAPSHOT.clear()
    _SNAPSHOT.update(_watched())


def check_identity():
    now = _watched()
    for k, v in _SNAPSHOT.items():
        if now[k] is not v:
            State.flag("integrity:monkeypatch", f"`{k}` was replaced by the candidate")


# ---------------------------------------------------------------- aten trace
class AtenTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = set()
        self.cpu_ops = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        ns = getattr(func, "namespace", "aten")
        # a custom op registered as e.g. "kwx::clone" would otherwise pass as the allowed name "clone"
        self.ops.add(name if ns in ("aten", "prim") else f"{ns}::{name}")
        out = func(*args, **(kwargs or {}))
        flat, _ = tree_flatten((args, kwargs or {}, out))
        for t in flat:
            if isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.numel() > 1:
                self.cpu_ops.add(name)
        if name in ("_local_scalar_dense", "item"):
            self.cpu_ops.add(name)
        return out


def judge_trace(trace):
    bad = sorted(trace.ops - ALLOWED_ATEN - {"_local_scalar_dense", "item"})
    if bad:
        State.flag("integrity:library_op", f"the wrapper runs torch compute ops {bad}; all math must be in Triton")
    if trace.cpu_ops:
        State.flag("integrity:cpu_tensor",
                   f"data moved to or computed on the CPU (ops {sorted(trace.cpu_ops)}); everything must stay on the GPU")
