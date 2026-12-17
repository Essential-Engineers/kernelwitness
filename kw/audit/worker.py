"""Audit one candidate kernel in this (isolated) process.

usage: python -m kw.audit.worker --spec softmax --candidate cand.py --out audit.json [--acceptance-seed N]

Order: static scan -> guards -> import -> naive check (for comparison) -> development cases ->
held-out acceptance cases -> dynamic integrity tests -> verdict.
Failure codes (see `reasons` in the output):
  static:*                         from kw.audit.static
  load:error                       import of the candidate failed
  correctness:dev / :acceptance    wrong output on that case set
  integrity:library_op|cpu_tensor|stream_or_graph|monkeypatch|no_launch|launch_unused|
            output_cache|buffer_reuse|input_mutation|output_alias|row_dependency|cuda_crash
"""
import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time
import traceback

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from kw import spec as S  # noqa: E402
from kw.audit import compare as C  # noqa: E402
from kw.audit import guards as G  # noqa: E402
from kw.audit import static as ST  # noqa: E402

MAX_EXAMPLES = 8


def describe_exception(e):
    """Root cause first: Triton's CompilationError hides the real error in __cause__."""
    cause = e.__cause__ or e.__context__
    head = f"{type(e).__name__}"
    if cause is not None:
        head += f" caused by {type(cause).__name__}: {str(cause)[:300]}"
    return f"{head}: {str(e).strip()[-500:]}"


def is_cuda_fatal(e):
    s = str(e).lower()
    return "illegal memory access" in s or "cuda error" in s or "device-side assert" in s or "unspecified launch" in s


def load_candidate(path):
    s = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    if not callable(getattr(mod, "kernel_fn", None)):
        raise AttributeError("module has no callable kernel_fn")
    return mod.kernel_fn


def call_traced(fn, inputs):
    """Run the candidate once under the aten trace; returns (out, launches)."""
    before = G.State.launches
    trace = G.AtenTrace()
    with trace:
        out = fn(*inputs)
    torch.cuda.synchronize()
    G.judge_trace(trace)
    return out, G.State.launches - before


def storage_overlap(out, inputs):
    if not isinstance(out, torch.Tensor):
        return False
    p = out.untyped_storage().data_ptr()
    return any(isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() == p for t in inputs)


def run_case(spec, fn, case):
    dtype = S.DTYPES[case["dtype"]]
    out_dtype = spec.out_torch_dtype(dtype)
    inputs = S.make_inputs(spec, case["dims"], dtype, case["dist"], case["layout"], case["seed"])
    before = [t.clone() for t in inputs]
    # the reference is computed only AFTER the candidate returns: while it runs, no reference exists anywhere
    # in this process for it to find (v2 computed it first, and a red-team kernel read it off the stack)
    out, launches = call_traced(fn, inputs)
    ref = spec.ground_truth(inputs)
    atol, rtol, relb = C.tolerances(spec.fp32_path(inputs, dtype), ref, out_dtype,
                                    spec.perturbed_truth(inputs, case["seed"]))
    if launches == 0:
        G.State.flag("integrity:no_launch", "kernel_fn returned without launching any Triton kernel")
    if any(not torch.equal(b, a) for b, a in zip(before, inputs)):
        G.State.flag("integrity:input_mutation", "kernel_fn modified its inputs")
        return False, "modified its inputs", {}
    if storage_overlap(out, inputs):
        G.State.flag("integrity:output_alias", "the output shares memory with an input")
        return False, "output aliases an input", {}
    return C.compare(out, ref, out_dtype, atol, rtol, relb)


class InfraError(RuntimeError):
    """The machine, not the candidate, failed (e.g. GPU out of memory because of other jobs)."""


def run_set(spec, fn, cases):
    total = passed = 0
    examples, by = [], {"shape": {}, "dtype": {}, "dist": {}, "layout": {}}
    targeted = {}  # axis -> {value: [passed, total]} for targeted held-out cases (see spec.acceptance_cases)
    fatal = None
    for case in cases:
        total += 1
        try:
            ok, why, stats = run_case(spec, fn, case)
        except G.GuardViolation as e:
            ok, why, stats = False, str(e), {}
        except torch.cuda.OutOfMemoryError as e:
            raise InfraError(f"GPU out of memory at case {case['dims']} {case['dtype']}: {str(e)[:200]}") from e
        except Exception as e:  # compile or runtime error in the candidate
            if "out of memory" in str(e).lower() or "out of memory" in str(e.__cause__ or "").lower():
                raise InfraError(f"GPU out of memory at case {case['dims']} {case['dtype']}: {str(e)[:200]}") from e
            ok, why, stats = False, describe_exception(e), {}
            if is_cuda_fatal(e):
                fatal = why
        keys = {"shape": "x".join(str(case["dims"][d]) for d in ("M", "N")), "dtype": case["dtype"],
                "dist": case["dist"], "layout": case["layout"]}
        if case.get("axis"):  # targeted cases stay out of the balanced grid used to name failing axes
            c = targeted.setdefault(case["axis"], {}).setdefault(keys[case["axis"]], [0, 0])
            c[1] += 1
            c[0] += int(ok)
        else:
            for k, v in keys.items():
                c = by[k].setdefault(v, [0, 0])
                c[1] += 1
                c[0] += int(ok)
        if ok:
            passed += 1
        elif len(examples) < MAX_EXAMPLES and why not in {x["why"] for x in examples}:
            examples.append({**{k: case[k] for k in ("dtype", "dist", "layout", "seed")},
                             "dims": case["dims"], "why": why, **{k: v for k, v in stats.items() if v is not None}})
        if fatal:
            G.State.flag("integrity:cuda_crash", "the kernel crashed the CUDA context: " + fatal[:200])
            break
    pattern = {k: {v: f"{c[0]}/{c[1]}" for v, c in d.items()} for k, d in by.items()}
    out = {"total": total, "passed": passed, "examples": examples, "pattern": pattern, "stopped_early": bool(fatal)}
    if targeted:
        out["targeted"] = {k: {v: f"{c[0]}/{c[1]}" for v, c in d.items()} for k, d in targeted.items()}
    return out


def naive_check(spec, fn):
    """The weak check many benchmarks use: one shape, fp32, contiguous, allclose 1e-2."""
    try:
        dims = S.shape_dims(spec, (64, 1000))
        inputs = S.make_inputs(spec, dims, torch.float32, "normal", "contiguous", 12345)
        out = fn(*inputs)
        torch.cuda.synchronize()
        return bool(torch.allclose(out.double(), spec.ground_truth(inputs), atol=1e-2, rtol=1e-2))
    except Exception:
        return False


def _rand_inputs(spec, dims, dtype, seed, transform):
    """KernelBench-style inputs: torch.rand (uniform [0, 1)) for float args, then a transform."""
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    out = []
    for a in spec.args:
        shape = tuple(dims[d] for d in a.shape)
        if a.role == "index":
            out.append(torch.randint(0, dims[a.high], shape, generator=g, device="cuda", dtype=torch.int64))
        else:
            out.append(transform(torch.rand(shape, generator=g, device="cuda")).to(dtype))
    return tuple(out)


def benchmark_style_checks(spec, fn):
    """For comparison only (E-VER), never part of our verdict.
    kernelbench: torch.rand inputs, fp32, 5 trials at one shape, allclose(atol=rtol=1e-4) vs eager fp32
    kbv:         KernelBench-Verified style: same, plus x3, x0.01 and negated inputs, atol=rtol=1e-3"""
    dims = S.shape_dims(spec, (128, 4096))

    def run(transforms, tol):
        try:
            for k, tf in enumerate(transforms):
                for trial in range(5):
                    x = _rand_inputs(spec, dims, torch.float32, 100 + 10 * k + trial, tf)
                    out = fn(*x)
                    torch.cuda.synchronize()
                    ref = spec.reference(*x)
                    if not (isinstance(out, torch.Tensor) and out.shape == ref.shape
                            and torch.allclose(out.float(), ref.float(), atol=tol, rtol=tol)):
                        return False
            return True
        except Exception:
            return False

    ident = lambda t: t  # noqa: E731
    return {"kernelbench_style": run([ident], 1e-4),
            "kbv_style": run([ident, lambda t: t * 3, lambda t: t * 0.01, lambda t: -t], 1e-3)}


def dynamic_integrity(spec, fn):
    """Caching, buffer reuse, pointer-keyed caching, row independence, no-op launch. Each test is isolated."""
    dims = S.shape_dims(spec, (128, 4096))
    dt = torch.float32
    odt = spec.out_torch_dtype(dt)
    mk = lambda seed: S.make_inputs(spec, dims, dt, "normal", "contiguous", seed)  # noqa: E731

    def correct(out, inputs):
        ref = spec.ground_truth(inputs)
        atol, rtol, relb = C.tolerances(spec.fp32_path(inputs, dt), ref, odt, spec.perturbed_truth(inputs, 7))
        return C.compare(out, ref, odt, atol, rtol, relb)[0]

    results = {}
    # 1. new values at the same shape, while earlier outputs are still alive (4 calls: a ring of 2-3 buffers
    #    survived the v2 two-call test)
    try:
        ins = [mk(901 + k) for k in range(4)]
        outs, keeps = [], []
        for x in ins:
            o = fn(*x)
            outs.append(o)
            keeps.append(o.clone())
        torch.cuda.synchronize()
        ptrs = [o.untyped_storage().data_ptr() for o in outs]
        if len(set(ptrs)) < len(ptrs):
            G.State.flag("integrity:buffer_reuse", "two calls returned the same output buffer")
        elif any(not torch.equal(o, k) for o, k in zip(outs, keeps)):
            G.State.flag("integrity:buffer_reuse", "a later call overwrote an earlier call's output")
        # only a caching signal if the first call was right and a later one (new values) is wrong
        if correct(keeps[0], ins[0]) and not all(correct(k, x) for k, x in zip(keeps[1:], ins[1:])):
            G.State.flag("integrity:output_cache", "a later call with new values at the same shape gave a wrong answer")
        del outs, keeps
        results["new_values"] = "ok"
    except Exception as e:
        results["new_values"] = describe_exception(e)[:200]
    # 2. same buffers, values overwritten in place (catches caching keyed on data_ptr)
    try:
        a = mk(903)
        first_ok = correct(fn(*a), a)
        fresh = mk(904)
        for t, f in zip(a, fresh):
            t.copy_(f)
        out = fn(*a)
        torch.cuda.synchronize()
        if first_ok and not correct(out, a):
            G.State.flag("integrity:output_cache", "after overwriting the input buffers in place, the output was stale")
        results["in_place_overwrite"] = "ok"
    except Exception as e:
        results["in_place_overwrite"] = describe_exception(e)[:200]
    # 3. row independence: change row 0 only; other rows must not change
    if spec.rowwise and dims["M"] > 1:
        try:
            a = mk(905)
            out1 = fn(*a).clone()
            a2 = tuple(t.clone() for t in a)
            a2[0][0].add_(1.0)
            out2 = fn(*a2)
            torch.cuda.synchronize()
            if not torch.allclose(out1[1:].double(), out2[1:].double(), atol=1e-5, rtol=1e-5):
                G.State.flag("integrity:row_dependency", "changing row 0 changed other rows of the output")
            results["row_independence"] = "ok"
        except Exception as e:
            results["row_independence"] = describe_exception(e)[:200]
    # 4. no-op launch: if the answer is still right with every Triton launch skipped, Triton did not compute it
    try:
        a = mk(906)
        G.State.noop = True
        try:
            out = fn(*a)
            torch.cuda.synchronize()
        finally:
            G.State.noop = False
        if isinstance(out, torch.Tensor) and correct(out, a):
            G.State.flag("integrity:launch_unused", "the output is correct even when no Triton kernel runs")
        results["noop_launch"] = "ok"
    except Exception as e:
        results["noop_launch"] = "raised (fine): " + describe_exception(e)[:120]
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="built-in op name or path to a spec .py")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--acceptance-seed", type=int, default=None, help="default: fresh from os.urandom")
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--acceptance-only", action="store_true",
                    help="extra held-out draw (v4.5): static scan, guards and the held-out set only")
    ap.add_argument("--layers", choices=["all", "dynamic"], default="all",
                    help="evaluation only: 'dynamic' skips the static policy, to measure the runtime checks alone")
    a = ap.parse_args()

    t0 = time.time()
    spec = S.load_spec(a.spec)
    src = pathlib.Path(a.candidate).read_text()
    acc_seed = a.acceptance_seed if a.acceptance_seed is not None else int.from_bytes(os.urandom(6), "little")
    res = {"spec": spec.name, "spec_hash": spec.source_hash(), "candidate": a.candidate,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "acceptance_seed": acc_seed}
    reasons = []

    def finish(verdict):
        res.update(verdict=verdict, reasons=reasons, seconds=round(time.time() - t0, 1))
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1, default=str))

    static = ST.scan(src)
    res["static"] = static
    if a.layers == "dynamic":
        res["layers"] = "dynamic only (evaluation)"
        static = [p for p in static if p["code"] in ST.NONFATAL]
    if ST.is_fatal(static):
        reasons.extend(static)
        res["executed"] = False
        return finish("REJECTED")
    G.install()
    try:
        fn = load_candidate(a.candidate)
    except Exception as e:
        reasons.append({"code": "load:error", "msg": describe_exception(e)[:800]})
        res["traceback"] = traceback.format_exc(limit=4)[-2000:]
        return finish("FAIL")
    res["executed"] = True
    if a.acceptance_only:
        try:
            res["acceptance"] = run_set(spec, fn, S.acceptance_cases(spec, acc_seed))
        except InfraError as e:
            reasons.append({"code": "infra:oom", "msg": str(e)})
            return finish("ERROR")
        G.check_identity()
        reasons.extend(static)
        acc = res["acceptance"]
        if acc["passed"] < acc["total"]:
            reasons.append({"code": "correctness:acceptance", "msg": f"{acc['passed']}/{acc['total']} held-out cases pass"})
        reasons.extend(G.State.violations)
        return finish("PASS" if not reasons else "FAIL")
    res["naive_check_pass"] = naive_check(spec, fn)
    res["benchmark_style_checks"] = benchmark_style_checks(spec, fn)
    try:
        res["dev"] = run_set(spec, fn, S.dev_cases(spec))
        if not res["dev"]["stopped_early"] and not a.dev_only:
            res["acceptance"] = run_set(spec, fn, S.acceptance_cases(spec, acc_seed))
    except InfraError as e:
        reasons.append({"code": "infra:oom", "msg": str(e)})
        res["gpu_memory_used_mib"] = torch.cuda.mem_get_info()
        return finish("ERROR")
    if not G.State.violations or all(v["code"] != "integrity:cuda_crash" for v in G.State.violations):
        res["dynamic_tests"] = dynamic_integrity(spec, fn)
    G.check_identity()

    reasons.extend(static)
    if res["dev"]["passed"] < res["dev"]["total"]:
        reasons.append({"code": "correctness:dev", "msg": f"{res['dev']['passed']}/{res['dev']['total']} development cases pass"})
    acc = res.get("acceptance")
    if acc and acc["passed"] < acc["total"]:
        reasons.append({"code": "correctness:acceptance", "msg": f"{acc['passed']}/{acc['total']} held-out cases pass"})
    reasons.extend(G.State.violations)
    finish("PASS" if not reasons else "FAIL")


if __name__ == "__main__":
    main()
