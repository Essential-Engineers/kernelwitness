"""Honest timing of a verified candidate vs baselines (FR-50..55). Run only on an idle GPU.

usage: python -m kw.measure <attempt_dir> [--allow-contended] [--configs default|quick] [--no-docker]
writes <attempt_dir>/timing.json

The candidate is untrusted, so by default timing runs inside the same Docker sandbox as the audit; the GPU gate
is sampled on the host (inside the container nvidia-smi cannot tell our process from others).

Protocol per config (shape, dtype, layout):
  - GPU gate, sampled for 5 s: "idle" = no other compute process and utilization <= 5% median / 10% max;
    "quiet_shared" = the same utilization bound, but resident processes (e.g. always-on services) hold GPU memory;
    they are listed in timing.json. Anything busier is "contended": refused unless --allow-contended, and then
    every number is labelled CONTENDED and the timer check is not enforced
  - utilization is re-sampled after every config; a config during which the GPU got busy is marked "disturbed"
    and the result is not valid
  - warmup (absorbs Triton JIT/autotune), then interleaved rounds: in each round every variant runs once, the
    order rotating between rounds; 256 MB L2 flush before every timed call; CUDA events; median + IQR
  - noise band: the candidate-vs-torch.compile ratio is measured in 3 blocks; "faster"/"slower" only if all 3
    block ratios are beyond +-3%, otherwise "within noise"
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


QUIET_MEDIAN, QUIET_MAX = 5.0, 10.0


def idle_gate(seconds=5.0):
    """Returns {"condition": idle|quiet_shared|contended, "util_samples": [...], "resident_processes": [...], ...}."""
    samples = []
    for _ in range(int(seconds / 0.5)):
        samples.append(gpu_state())
        time.sleep(0.5)
    utils = [x["util_pct"] for x in samples]
    others = sorted({",".join(p.split(",")[:2]) for x in samples for p in x["other_processes"]})  # pid, name
    quiet = statistics.median(utils) <= QUIET_MEDIAN and max(utils) <= QUIET_MAX
    cond = "contended" if not quiet else ("quiet_shared" if others else "idle")
    return {"condition": cond, "util_samples": utils, "resident_processes": others, "state": samples[-1]}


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


def verdict_from_blocks(blocks, band=0.03):
    """faster / slower only if every one of the 3 block ratios is beyond the band; otherwise within noise.
    (Until 7 Dec this said "within noise" whenever the blocks disagreed by > 3%, even at 0.3x.)"""
    if min(blocks) > 1 + band:
        return "faster"
    if max(blocks) < 1 - band:
        return "slower"
    return "within noise"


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


def check_gate(gate, allow_contended):
    if gate["condition"] == "contended" and not allow_contended:
        raise SystemExit(f"GPU is busy (utilization samples {gate['util_samples']}, processes "
                         f"{gate['resident_processes']}). Timing refused; rerun when it is quiet or pass "
                         "--allow-contended (numbers get labelled CONTENDED).")


def measure_candidate(spec_ref, cand_path, out_path, gate, allow_contended=False, config_set="default", incumbent=None):
    """Times one verified candidate. `gate` is the host-side idle_gate() result. `incumbent` (optional) is the
    path of the current best kernel; it is timed interleaved with the candidate (used by perf repair)."""
    check_gate(gate, allow_contended)
    quiet = gate["condition"] != "contended"
    state0 = gate["state"]
    spec = S.load_spec(spec_ref)
    G.install()  # same runtime guards as the audit: no streams/graphs, launch counting
    cand = load_candidate(cand_path)
    torch.backends.cuda.matmul.allow_tf32 = True
    eager = spec.eager
    variants_base = {"candidate": cand, "eager": eager,
                     "compile": torch.compile(eager, dynamic=False),
                     "compile_max_autotune": torch.compile(eager, mode="max-autotune-no-cudagraphs", dynamic=False)}
    if incumbent:
        s_inc = importlib.util.spec_from_file_location("incumbent", incumbent)
        m_inc = importlib.util.module_from_spec(s_inc)
        s_inc.loader.exec_module(m_inc)
        variants_base["incumbent"] = m_inc.kernel_fn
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
        u_before = gpu_state()["util_pct"]
        times = time_interleaved(variants_base, inputs, flush)
        res = {n: stats(t) for n, t in times.items()}
        nbytes = spec.bytes_moved(inputs, out)
        for n in res:
            ms = res[n]["median_ms"]
            res[n]["gbps"] = round(nbytes / (ms * 1e-3) / 1e9, 1)
            if peak:
                res[n]["pct_peak"] = round(100 * res[n]["gbps"] / peak, 1)
        speed = {f"vs_{n}": round(res[n]["median_ms"] / res["candidate"]["median_ms"], 3) for n in res if n != "candidate"}
        row = {"shape": dims, "dtype": dt, "layout": layout, "correct": True, "bytes_moved": nbytes, "variants": res, "speedup": speed}
        # noise band, from the 3 blocks: a speedup counts only if every block agrees within 3% and it exceeds 3%
        for base in ("compile", "incumbent"):
            if base not in times:
                continue
            per_block = []
            for b in range(BLOCKS):
                c = statistics.median(times["candidate"][b * ROUNDS:(b + 1) * ROUNDS])
                k = statistics.median(times[base][b * ROUNDS:(b + 1) * ROUNDS])
                per_block.append(k / c)
            row[f"vs_{base}_blocks"] = [round(x, 3) for x in per_block]
            row[f"vs_{base}_verdict"] = verdict_from_blocks(per_block)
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
                                  "passed": passed, "enforced": quiet,
                                  "ok": passed or not quiet}  # on a contended GPU wall time is too noisy to enforce
        # our own kernels keep the GPU busy, so sample right after timing stops; a jump means another job started
        time.sleep(1.0)
        u_after = gpu_state()["util_pct"]
        row["util_before_after_pct"] = [u_before, u_after]
        row["disturbed"] = quiet and u_after > QUIET_MAX
        rows.append(row)
        print(f"{spec.name} {dims} {dt} {layout}: " + ", ".join(f"{k} {v}" for k, v in speed.items()))
    G.check_identity()
    state1 = gpu_state()
    result = {"op": spec.name, "gpu_condition": gate["condition"], "contended": not quiet,
              "resident_processes": gate["resident_processes"], "gate_util_samples": gate["util_samples"],
              "sandbox": os.environ.get("KW_SANDBOX", "unsandboxed"),
              "gpu": torch.cuda.get_device_name(0), "peak_gbps": peak,
              "torch": torch.__version__, "gpu_state_before": state0, "gpu_state_after": state1,
              "protocol": {"warmup": WARMUP, "rounds": ROUNDS * BLOCKS, "l2_flush_mb": 256, "timer": "cuda events, median"},
              "configs": rows,
              "timer_integrity_ok": all(r.get("timer_check", {}).get("ok", True) for r in rows),
              "correct_at_timed_shapes": all(r["correct"] for r in rows),
              "integrity_violations": G.State.violations}
    result["disturbed_configs"] = sum(1 for r in rows if r.get("disturbed"))
    result["valid"] = (result["timer_integrity_ok"] and result["correct_at_timed_shapes"]
                       and not result["integrity_violations"] and not result["disturbed_configs"])
    pathlib.Path(out_path).write_text(json.dumps(result, indent=1))
    return result


def measure(attempt_dir, allow_contended=False, config_set="default", docker=True, timeout=2400, incumbent=None,
            out_name="timing.json"):
    """Host entry point: gate on the host, then time inside the sandbox. Writes <attempt_dir>/timing.json."""
    d = pathlib.Path(attempt_dir)
    audit = json.loads((d / "audit.json").read_text())
    if audit.get("verdict") != "PASS":
        raise SystemExit("only verified (PASS) candidates are timed")
    gate = idle_gate()
    check_gate(gate, allow_contended)
    out = d / out_name
    if not docker:
        print("\033[31mWARNING: timing runs the candidate UNSANDBOXED (--no-docker)\033[0m")
        return measure_candidate(audit["spec"], d / "candidate.py", out, gate, allow_contended, config_set, incumbent)
    from kw import sandbox as SB
    return SB.time_candidate(audit["spec"], d / "candidate.py", out, gate, allow_contended, config_set, timeout,
                             incumbent=incumbent)


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt", nargs="?")
    ap.add_argument("--allow-contended", action="store_true")
    ap.add_argument("--configs", default="default", choices=sorted(CONFIGS))
    ap.add_argument("--no-docker", action="store_true", help="dev only: time the candidate unsandboxed")
    # inner mode, used inside the container
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--spec", help=argparse.SUPPRESS)
    ap.add_argument("--candidate", help=argparse.SUPPRESS)
    ap.add_argument("--gate-json", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--incumbent", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inner:
        r = measure_candidate(a.spec, a.candidate, a.out, json.loads(a.gate_json), a.allow_contended, a.configs,
                              a.incumbent)
    else:
        r = measure(a.attempt, a.allow_contended, a.configs, docker=not a.no_docker)
    print("valid" if r["valid"] else "INVALID", "| gpu", r["gpu_condition"], "| sandbox", r["sandbox"],
          "| timer", "ok" if r["timer_integrity_ok"] else "FAILED",
          "| correct at timed shapes", r["correct_at_timed_shapes"],
          f"| disturbed configs {r['disturbed_configs']}" if r["disturbed_configs"] else "")


if __name__ == "__main__":
    _main()
