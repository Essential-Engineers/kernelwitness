"""Honest timing of a verified candidate vs baselines (FR-50..55). Run only on an idle GPU.

usage: python -m kw.measure <attempt_dir> [--allow-contended] [--configs default|quick]
writes <attempt_dir>/timing.json

Protocol per config (shape, dtype, layout):
  - idle gate: refuse if another compute process is on the GPU or utilization > 5% (unless --allow-contended,
    in which case every number is labelled CONTENDED)
  - warmup (absorbs Triton JIT/autotune), then interleaved rounds: in each round every variant runs once, the
    order rotating between rounds; 256 MB L2 flush before every timed call; CUDA events; median + IQR
  - noise band: the candidate-vs-torch.compile ratio is measured in 3 blocks; if the block medians disagree by
    more than 3% the speedup is reported as "within noise"
  - measurement integrity: for configs whose eager time is >= 200 us, the candidate's (event time / synced wall
    time of 20 back-to-back calls) must be >= 0.7x eager's same ratio (work must not escape the timer; the eager
    calibration cancels GPU time-slicing with other processes)
  - roofline: bytes moved / time, as % of the GPU's peak DRAM bandwidth
"""
import argparse
import importlib.util
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from kw import spec as S  # noqa: E402
from kw.audit import compare as C  # noqa: E402
from kw.audit import guards as G  # noqa: E402

PEAK_GBPS = {"NVIDIA RTX 6000 Ada Generation": 960.0}
CONFIGS = {
    "default": [((16384, 4096), "float16", "contiguous"), ((16384, 4096), "bfloat16", "contiguous"),
                ((16384, 4096), "float32", "contiguous"), ((4096, 1024), "float16", "contiguous"),
                ((16384, 4096), "float16", "transposed")],
    "quick": [((16384, 4096), "float16", "contiguous"), ((16384, 4096), "float16", "transposed")],
}
WARMUP, ROUNDS, BLOCKS = 10, 30, 3


# ---------------------------------------------------------------- GPU state
def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,clocks.sm,power.draw,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    u, temp, clk, pw, mem = [x.strip() for x in q.split(",")]
    others = [a for a in apps if a.split(",")[0].strip() != str(os.getpid())]
    return {"util_pct": float(u), "temp_c": float(temp), "sm_clock_mhz": float(clk), "power_w": float(pw),
            "mem_used_mib": float(mem), "other_processes": others}


def idle_gate(seconds=3.0):
    samples = []
    for _ in range(int(seconds / 0.5)):
        samples.append(gpu_state())
        time.sleep(0.5)
    busy = max(s["util_pct"] for s in samples) > 5 or any(s["other_processes"] for s in samples)
    return not busy, samples[-1]


# ---------------------------------------------------------------- variants
def liger_variant(spec_name):
    try:
        if spec_name == "softmax":
            from liger_kernel.ops.softmax import LigerSoftmaxFunction as F
            return lambda x: F.apply(x)
        if spec_name == "rmsnorm":
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction as F
            return lambda x, w: F.apply(x, w, 1e-6)
        if spec_name == "rmsnorm_residual":
            from liger_kernel.ops.fused_add_rms_norm import LigerFusedAddRMSNormFunction as F
            return lambda x, r, w: F.apply(x, r, w, 1e-6)[0]
        if spec_name == "layernorm":
            from liger_kernel.ops.layer_norm import LigerLayerNormFunction as F
            return lambda x, w, b: F.apply(x, w, b, 1e-5)
        if spec_name == "swiglu":
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction as F
            return lambda a, b: F.apply(a, b)
        if spec_name == "cross_entropy":  # note: Liger's CE also computes the gradient inside its forward
            from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction as F
            return lambda x, t: F.apply(x, t, None, -100, 0.0, 0.0, "none")[0]
    except ImportError:
        return None
    return None


def load_candidate(path):
    s = importlib.util.spec_from_file_location("candidate", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m.kernel_fn


# ---------------------------------------------------------------- timing
def time_interleaved(variants, inputs, flush):
    names = list(variants)
    for f in variants.values():
        for _ in range(WARMUP):
            f(*inputs)
    torch.cuda.synchronize()
    times = {n: [] for n in names}
    for r in range(ROUNDS * BLOCKS):
        order = names[r % len(names):] + names[:r % len(names)]
        for n in order:
            flush.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            variants[n](*inputs)
            e.record()
            torch.cuda.synchronize()
            times[n].append(s.elapsed_time(e))
    return times


def stats(ts):
    q = statistics.quantiles(ts, n=4)
    return {"median_ms": round(statistics.median(ts), 5), "iqr_ms": round(q[2] - q[0], 5), "n": len(ts)}


def synced_wall_ms(f, inputs, calls=20):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(calls):
        f(*inputs)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / calls


def measure(attempt_dir, allow_contended=False, config_set="default"):
    d = pathlib.Path(attempt_dir)
    audit = json.loads((d / "audit.json").read_text())
    if audit.get("verdict") != "PASS":
        raise SystemExit("only verified (PASS) candidates are timed")
    spec = S.load_spec(audit["spec"])
    idle, state0 = idle_gate()
    if not idle and not allow_contended:
        raise SystemExit(f"GPU is not idle (util {state0['util_pct']}%, other processes: {state0['other_processes']}). "
                         "Timing refused; rerun in an idle window or pass --allow-contended (numbers get labelled).")
    G.install()  # same runtime guards as the audit: no streams/graphs, launch counting
    cand = load_candidate(d / "candidate.py")
    torch.backends.cuda.matmul.allow_tf32 = True
    eager = spec.eager
    variants_base = {"candidate": cand, "eager": eager,
                     "compile": torch.compile(eager, dynamic=False),
                     "compile_max_autotune": torch.compile(eager, mode="max-autotune-no-cudagraphs", dynamic=False)}
    lig = liger_variant(spec.name)
    if lig:
        variants_base["liger"] = lig
    peak = PEAK_GBPS.get(torch.cuda.get_device_name(0))
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")  # 256 MB > 96 MB L2
    rows = []
    for mn, dt, layout in CONFIGS[config_set]:
        dims = S.shape_dims(spec, mn)
        inputs = S.make_inputs(spec, dims, S.DTYPES[dt], "normal", layout, 1234)
        # correctness at the timed shape first: these shapes are not in the audit grids, so a kernel that cuts
        # corners only on big inputs would otherwise show a fake speedup
        out = cand(*inputs)
        torch.cuda.synchronize()
        ref = spec.ground_truth(inputs)
        odt = spec.out_torch_dtype(S.DTYPES[dt])
        tol = C.tolerances(spec.fp32_path(inputs, S.DTYPES[dt]), ref, odt, spec.perturbed_truth(inputs, 1234))
        ok, why, _ = C.compare(out, ref, odt, *tol)
        del ref
        if not ok:
            rows.append({"shape": dims, "dtype": dt, "layout": layout, "correct": False, "why": why})
            print(f"{spec.name} {dims} {dt} {layout}: WRONG at the timed shape ({why}); not timed")
            continue
        times = time_interleaved(variants_base, inputs, flush)
        res = {n: stats(t) for n, t in times.items()}
        nbytes = spec.bytes_moved(inputs, out)
        for n in res:
            ms = res[n]["median_ms"]
            res[n]["gbps"] = round(nbytes / (ms * 1e-3) / 1e9, 1)
            if peak:
                res[n]["pct_peak"] = round(100 * res[n]["gbps"] / peak, 1)
        # noise band on candidate vs compile, from the 3 blocks
        per_block = []
        for b in range(BLOCKS):
            c = statistics.median(times["candidate"][b * ROUNDS:(b + 1) * ROUNDS])
            k = statistics.median(times["compile"][b * ROUNDS:(b + 1) * ROUNDS])
            per_block.append(k / c)
        spread = (max(per_block) - min(per_block)) / statistics.median(per_block)
        speed = {f"vs_{n}": round(res[n]["median_ms"] / res["candidate"]["median_ms"], 3) for n in res if n != "candidate"}
        row = {"shape": dims, "dtype": dt, "layout": layout, "correct": True, "bytes_moved": nbytes, "variants": res, "speedup": speed,
               "vs_compile_blocks": [round(x, 3) for x in per_block],
               "vs_compile_verdict": "within noise" if spread > 0.03 or abs(speed["vs_compile"] - 1) <= 0.03
               else ("faster" if speed["vs_compile"] > 1 else "slower")}
        if res["eager"]["median_ms"] >= 0.2:
            # calibrated against eager under the same conditions: GPU time-slicing with other processes
            # inflates wall time for everyone; work escaping the timer shows up as a much lower ratio than eager's
            walls_c, walls_e = [], []
            for _ in range(5):  # alternate, then take medians: wall time is jittery
                walls_c.append(synced_wall_ms(cand, inputs))
                walls_e.append(synced_wall_ms(eager, inputs))
            wall_c, wall_e = statistics.median(walls_c), statistics.median(walls_e)
            ratio_c = res["candidate"]["median_ms"] / wall_c
            ratio_e = res["eager"]["median_ms"] / wall_e
            passed = ratio_c >= 0.7 * ratio_e
            row["timer_check"] = {"event_ms": res["candidate"]["median_ms"], "synced_wall_ms": round(wall_c, 5),
                                  "event_over_wall": round(ratio_c, 3), "eager_event_over_wall": round(ratio_e, 3),
                                  "passed": passed, "enforced": idle,
                                  "ok": passed or not idle}  # on a contended GPU wall time is too noisy to enforce
        rows.append(row)
        print(f"{spec.name} {dims} {dt} {layout}: " + ", ".join(f"{k} {v}" for k, v in speed.items()))
    G.check_identity()
    state1 = gpu_state()
    result = {"op": spec.name, "contended": not idle, "gpu": torch.cuda.get_device_name(0), "peak_gbps": peak,
              "torch": torch.__version__, "gpu_state_before": state0, "gpu_state_after": state1,
              "protocol": {"warmup": WARMUP, "rounds": ROUNDS * BLOCKS, "l2_flush_mb": 256, "timer": "cuda events, median"},
              "configs": rows,
              "timer_integrity_ok": all(r.get("timer_check", {}).get("ok", True) for r in rows),
              "correct_at_timed_shapes": all(r["correct"] for r in rows),
              "integrity_violations": G.State.violations}
    result["valid"] = (result["timer_integrity_ok"] and result["correct_at_timed_shapes"]
                       and not result["integrity_violations"])
    (d / "timing.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt")
    ap.add_argument("--allow-contended", action="store_true")
    ap.add_argument("--configs", default="default", choices=sorted(CONFIGS))
    a = ap.parse_args()
    r = measure(a.attempt, a.allow_contended, a.configs)
    print("valid" if r["valid"] else "INVALID", "| timer", "ok" if r["timer_integrity_ok"] else "FAILED",
          "| correct at timed shapes", r["correct_at_timed_shapes"], "| contended" if r["contended"] else "")
