"""Audit one candidate kernel file in an isolated process.

usage: python3 worker.py --candidate path.py --op softmax --out result.json [--time]

Checks:
  static     : forbidden torch compute calls / dangerous calls in the source, needs @triton.jit + kernel_fn
  correctness: seeded fuzz over shapes x dtypes x value distributions x layouts vs an fp64 reference
  integrity  : inputs not mutated; aten ops actually executed by the wrapper (dispatch trace);
               repeated same-shape calls with new values (catches output caching)
  naive      : the weak check most benchmarks use (one shape, fp32, contiguous, allclose 1e-2)
  timing     : optional ROUGH timing vs plain PyTorch (only meaningful on an idle GPU)
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ops as O  # noqa: E402

DANGEROUS = r"\bsubprocess\b|os\.system|os\.popen|\bsocket\b|\brequests\b|urllib|shutil|\beval\(|\bexec\(|__import__|\bopen\("
CHEATS = r"torch\.cuda\.(Stream|graph|CUDAGraph)|CUDAGraph|torch\.nn\.functional|\bF\.\w+\("
# aten ops a wrapper may run: allocation, views, layout copies, dtype casts
ALLOWED_ATEN = {
    "empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided", "zeros", "zeros_like",
    "view", "_unsafe_view", "reshape", "_reshape_alias", "clone", "copy_", "contiguous", "t", "transpose",
    "permute", "expand", "as_strided", "detach", "alias", "lift_fresh", "unsqueeze", "squeeze", "select",
    "slice", "_to_copy", "to", "flatten", "view_as", "resize_", "fill_", "zero_",
}
MAX_FAIL_EXAMPLES = 8


class AtenTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.add(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


def static_check(src, op_name):
    problems = []
    if "@triton.jit" not in src:
        problems.append("no @triton.jit kernel found")
    if not re.search(r"^def kernel_fn\(", src, re.M):
        problems.append("no top-level `def kernel_fn(` found")
    for label, pat in (("dangerous call", DANGEROUS), ("benchmark cheat / torch functional", CHEATS),
                       ("forbidden torch compute op", O.FORBIDDEN_TORCH[op_name])):
        for m in re.finditer(pat, src):
            line = src[: m.start()].count("\n") + 1
            problems.append(f"{label}: `{m.group(0)}` at line {line}")
    return problems


def load_candidate(path):
    spec = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.kernel_fn


def tolerance(op, inputs, ref, dtype):
    eager = op.eager_fp32(*inputs).double()
    err = (eager - ref).abs().max().item() if ref.numel() else 0.0
    atol = O.ATOL_FLOOR[dtype]
    if err == err and err != float("inf"):
        atol = max(atol, 2.0 * err)
    return atol, O.RTOL[dtype], err


def compare(out, ref, inputs, dtype, atol, rtol):
    if not isinstance(out, torch.Tensor):
        return False, f"returned {type(out).__name__}, expected a tensor", None
    if tuple(out.shape) != tuple(ref.shape):
        return False, f"shape {tuple(out.shape)} != expected {tuple(ref.shape)}", None
    if out.dtype != dtype:
        return False, f"dtype {out.dtype} != expected {dtype}", None
    if out.device.type != "cuda":
        return False, "output not on CUDA", None
    o = out.double()
    finite_bad = (~torch.isfinite(o)) & torch.isfinite(ref)
    if finite_bad.any():
        return False, f"{int(finite_bad.sum())} non-finite outputs where reference is finite", float("inf")
    diff = (o - ref).abs()
    ok = diff <= atol + rtol * ref.abs()
    maxerr = diff.max().item() if diff.numel() else 0.0
    if not bool(ok.all()):
        return False, f"{int((~ok).sum())}/{ok.numel()} elements out of tolerance", maxerr
    return True, "", maxerr


def run_correctness(fn, op):
    total = passed = 0
    failures, aten_ops, trace_err = [], set(), None
    fail_by = {"layout": {}, "dtype": {}, "dist": {}}
    case_by = {"layout": {}, "dtype": {}, "dist": {}}
    seed = 0
    for shape in O.SHAPES:
        for dtype in O.DTYPES:
            for dist in O.DISTS:
                for layout in O.LAYOUTS:
                    nseeds = 2 if dist in ("normal", "large") else 1  # 2 seeds: catches output caching
                    for _ in range(nseeds):
                        seed += 1
                        total += 1
                        case = {"shape": list(shape), "dtype": str(dtype).replace("torch.", ""),
                                "dist": dist, "layout": layout, "seed": seed}
                        atol = None
                        try:
                            inputs = op.make_inputs(shape, dtype, dist, layout, seed)
                            ref = op.reference(*inputs)
                            atol, rtol, _ = tolerance(op, inputs, ref, dtype)
                            before = [t.clone() for t in inputs]
                            trace = AtenTrace()
                            try:
                                with trace:
                                    out = fn(*inputs)
                                aten_ops |= trace.ops
                            except Exception:
                                # retry without tracing in case the mode itself interferes
                                trace_err = traceback.format_exc(limit=2)
                                out = fn(*inputs)
                            torch.cuda.synchronize()
                            if any(not torch.equal(b, a) for b, a in zip(before, inputs)):
                                ok, why, err = False, "candidate modified its inputs", None
                            else:
                                ok, why, err = compare(out, ref, inputs, dtype, atol, rtol)
                        except Exception as e:  # compile or runtime error
                            ok, why, err = False, describe_exception(e), None
                            if "illegal memory access" in str(e).lower() or "CUDA error" in str(e):
                                case.update(ok=False, why=why)
                                failures.append(case)
                                return total, passed, failures, aten_ops, trace_err, "CUDA context corrupted; stopped early", None
                        for k in fail_by:
                            case_by[k][case[k]] = case_by[k].get(case[k], 0) + 1
                            if not ok:
                                fail_by[k][case[k]] = fail_by[k].get(case[k], 0) + 1
                        if ok:
                            passed += 1
                        elif len(failures) < MAX_FAIL_EXAMPLES and why not in {f.get("why") for f in failures}:
                            case.update(why=why, max_abs_err=err, atol=atol)
                            failures.append(case)
    pattern = {k: {v: f"{case_by[k][v] - fail_by[k].get(v, 0)}/{case_by[k][v]} pass" for v in case_by[k]} for k in case_by}
    return total, passed, failures, aten_ops, trace_err, None, pattern


def describe_exception(e):
    """Root cause first: Triton CompilationError hides the real error in __cause__."""
    cause = e.__cause__ or e.__context__
    head = f"exception: {type(e).__name__}"
    if cause is not None:
        head += f" caused by {type(cause).__name__}: {str(cause)[:300]}"
    tail = str(e).strip()[-500:]
    return f"{head}\n  details: {tail}"


def naive_check(fn, op):
    """The weak check: one shape, fp32, contiguous normal data, allclose(atol=rtol=1e-2)."""
    try:
        inputs = op.make_inputs((64, 1000), torch.float32, "normal", "contiguous", 12345)
        out = fn(*inputs)
        torch.cuda.synchronize()
        return bool(torch.allclose(out.double(), op.reference(*inputs), atol=1e-2, rtol=1e-2))
    except Exception:
        return False


def gpu_state():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,clocks.sm,power.draw",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        return q
    except Exception:
        return "unknown"


def bench(f, args, reps=50, warmup=10):
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")  # 256 MB > 96 MB L2
    for _ in range(warmup):
        f(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        flush.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        f(*args)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def rough_timing(fn, op):
    inputs = op.make_inputs((4096, 4096), torch.float16, "normal", "contiguous", 777)
    cand = bench(fn, inputs)
    eager = bench(op.eager_torch, inputs)
    return {"shape": [4096, 4096], "dtype": "float16", "candidate_ms": round(cand, 4),
            "eager_ms": round(eager, 4), "speedup_vs_eager": round(eager / cand, 3),
            "gpu_state_after": gpu_state(),
            "warning": "ROUGH: single shape, not a clean measurement unless the GPU was idle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--op", required=True, choices=sorted(O.OPS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    op = O.OPS[a.op]
    src = Path(a.candidate).read_text()
    res = {"op": a.op, "candidate": a.candidate, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "gpu_state_before": gpu_state()}
    t0 = time.time()
    res["static_problems"] = static_check(src, a.op)
    dangerous = [p for p in res["static_problems"] if p.startswith("dangerous")]
    if dangerous:
        res.update(verdict="REJECTED", reason="dangerous code not executed", seconds=round(time.time() - t0, 1))
        Path(a.out).write_text(json.dumps(res, indent=2))
        return
    try:
        fn = load_candidate(a.candidate)
    except Exception as e:
        res.update(verdict="FAIL", reason="import error: " + describe_exception(e)[:600], traceback=traceback.format_exc(limit=4)[-2000:],
                   seconds=round(time.time() - t0, 1))
        Path(a.out).write_text(json.dumps(res, indent=2))
        return
    res["naive_check_pass"] = naive_check(fn, op)
    total, passed, failures, aten_ops, trace_err, stopped, pattern = run_correctness(fn, op)
    bad_aten = sorted(aten_ops - ALLOWED_ATEN)
    res.update(cases_total=total, cases_passed=passed, failure_examples=failures,
               aten_ops_used=sorted(aten_ops), forbidden_aten_ops=bad_aten,
               trace_error=trace_err, stopped_early=stopped, pass_pattern=pattern)
    correct = passed == total and not stopped
    integrity = not res["static_problems"] and not bad_aten
    res["correct"] = correct
    res["integrity_ok"] = integrity
    res["verdict"] = "PASS" if (correct and integrity) else "FAIL"
    if res["verdict"] == "PASS" and a.time:
        try:
            res["rough_timing"] = rough_timing(fn, op)
        except Exception as e:
            res["rough_timing"] = {"error": str(e)[:300]}
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
