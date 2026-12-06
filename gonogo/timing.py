"""Timing pass for audited kernels: candidate vs eager PyTorch vs torch.compile.

usage: python3 timing.py                 # times every PASS candidate under runs/gonogo-*
       python3 timing.py --child ...      # internal: one candidate (or baselines) per process

Rules:
  - every timed config is re-checked for correctness against fp64 first; failing configs are not timed
  - large shapes only (kernel time >> launch overhead), N <= 8192 (the audited range)
  - same bench() for all three columns: L2 flushed, CUDA events, median of 50
  - torch.compile: fresh compile per (shape, dtype, layout) after dynamo reset, so no silent eager fallback
  - each candidate runs in its own process (LLM-written code)
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PEAK_GBS = 960.0

CONFIGS = [  # (M, N), dtype, layout
    ((16384, 8192), "float16", "contiguous"),
    ((16384, 8192), "bfloat16", "contiguous"),
    ((16384, 4096), "float16", "contiguous"),
    ((16384, 4096), "bfloat16", "contiguous"),
    ((16384, 4096), "float32", "contiguous"),
    ((65536, 1024), "float16", "contiguous"),
    ((16384, 4096), "float16", "transposed"),
]


def bytes_moved(op_name, m, n, es):
    if op_name == "softmax":
        return 2 * m * n * es
    if op_name == "rmsnorm_residual":
        return 3 * m * n * es + n * es
    return 2 * m * n * es + n * es  # bias_gelu


def child(a):
    import torch
    sys.path.insert(0, str(HERE))
    import ops as O
    import worker as W
    op = O.OPS[a.op]
    rows = []
    res = {"op": a.op, "candidate": a.candidate, "torch": torch.__version__, "gpu_before": W.gpu_state(), "rows": rows}
    try:
        if a.candidate == "BASELINE":
            import torch._dynamo
            fns = None
        else:
            fn = W.load_candidate(a.candidate)
        for shape, dt, layout in CONFIGS:
            dtype = getattr(torch, dt)
            inputs = op.make_inputs(shape, dtype, "normal", layout, 4242)
            row = {"shape": list(shape), "dtype": dt, "layout": layout}
            if a.candidate == "BASELINE":
                torch._dynamo.reset()
                comp = torch.compile(op.eager_torch, dynamic=False)
                comp(*inputs)
                torch.cuda.synchronize()
                row["eager_ms"] = W.bench(op.eager_torch, inputs)
                row["compile_ms"] = W.bench(comp, inputs)
            else:
                ref = op.reference(*inputs)
                atol, rtol, _ = W.tolerance(op, inputs, ref, dtype)
                try:
                    out = fn(*inputs)
                    torch.cuda.synchronize()
                    ok, why, _ = W.compare(out, ref, inputs, dtype, atol, rtol)
                except Exception as e:
                    ok, why = False, W.describe_exception(e)[:300]
                del ref
                row["correct"] = ok
                if ok:
                    row["cand_ms"] = W.bench(fn, inputs)
                else:
                    row["why"] = why
            rows.append(row)
            del inputs
            torch.cuda.empty_cache()
    except Exception as e:
        res["error"] = W.describe_exception(e)[:600]
    res["gpu_after"] = W.gpu_state()
    Path(a.out).write_text(json.dumps(res, indent=2))


def run_child(op, cand, out):
    cmd = [sys.executable, str(HERE / "timing.py"), "--child", "--op", op, "--candidate", cand, "--out", str(out)]
    try:
        subprocess.run(cmd, timeout=900, capture_output=True, text=True)
        return json.loads(Path(out).read_text())
    except Exception as e:
        return {"op": op, "candidate": cand, "error": f"child failed: {e}", "rows": []}


def main():
    out_dir = HERE / "runs" / f"timing-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    cands = []
    for audit in sorted(HERE.glob("runs/gonogo-*/*/attempt*/audit.json")):
        r = json.loads(audit.read_text())
        if r.get("verdict") == "PASS":
            cands.append((audit.parent.parent.name, audit.parent / "candidate.py"))
    print(f"{len(cands)} PASS candidates; results in {out_dir}", flush=True)

    base = {}
    for op in ("softmax", "rmsnorm_residual", "bias_gelu"):
        r = run_child(op, "BASELINE", out_dir / f"baseline_{op}.json")
        base[op] = {(tuple(x["shape"]), x["dtype"], x["layout"]): x for x in r["rows"]}
        print(f"baseline {op}: {r.get('error', 'ok')}  gpu {r.get('gpu_before')}", flush=True)

    table = []
    for i, (op, path) in enumerate(cands):
        tag = str(path.relative_to(HERE / "runs").parent)
        r = run_child(op, str(path), out_dir / f"cand{i:02d}_{op}.json")
        print(f"{tag}: {r.get('error', 'ok')}  gpu {r.get('gpu_before')}", flush=True)
        for row in r["rows"]:
            key = (tuple(row["shape"]), row["dtype"], row["layout"])
            b = base[op].get(key, {})
            m, n = row["shape"]
            es = {"float16": 2, "bfloat16": 2, "float32": 4}[row["dtype"]]
            rec = dict(op=op, cand=tag, shape=f"{m}x{n}", dtype=row["dtype"], layout=row["layout"],
                       correct=row["correct"], eager_ms=b.get("eager_ms"), compile_ms=b.get("compile_ms"))
            if row["correct"] and b:
                c = row["cand_ms"]
                rec.update(cand_ms=c, vs_eager=b["eager_ms"] / c, vs_compile=b["compile_ms"] / c,
                           cand_gbs=bytes_moved(op, m, n, es) / c / 1e6)
            else:
                rec["why"] = row.get("why", "no baseline")
            table.append(rec)
    (out_dir / "table.json").write_text(json.dumps(table, indent=2))

    lines = [f"# Timing pass {out_dir.name}", "",
             f"RTX 6000 Ada, peak {PEAK_GBS:.0f} GB/s. L2 flushed, CUDA events, median of 50. Inputs re-checked vs fp64 before timing.", "",
             "## Per op (contiguous fp16/bf16/fp32 and one transposed config)",
             "| Op | Config | Eager ms | compile ms | Best cand ms | Median cand ms | Best vs eager | Best vs compile | Best GB/s | Correct cands |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    from statistics import median
    for op in ("softmax", "rmsnorm_residual", "bias_gelu"):
        for shape, dt, layout in CONFIGS:
            rs = [t for t in table if t["op"] == op and t["shape"] == f"{shape[0]}x{shape[1]}" and t["dtype"] == dt and t["layout"] == layout]
            ok = [t for t in rs if "cand_ms" in t]
            if not rs:
                continue
            b = rs[0]
            if ok:
                best = min(ok, key=lambda t: t["cand_ms"])
                lines.append(f"| {op} | {shape[0]}x{shape[1]} {dt} {layout} | {b['eager_ms']:.3f} | {b['compile_ms']:.3f} | "
                             f"{best['cand_ms']:.3f} | {median(t['cand_ms'] for t in ok):.3f} | {best['vs_eager']:.2f}x | "
                             f"{best['vs_compile']:.2f}x | {best['cand_gbs']:.0f} | {len(ok)}/{len(rs)} |")
            else:
                lines.append(f"| {op} | {shape[0]}x{shape[1]} {dt} {layout} | {b['eager_ms']} | {b['compile_ms']} | - | - | - | - | - | 0/{len(rs)} |")
    bad = [t for t in table if not t["correct"]]
    lines += ["", f"## Correctness at timed shapes: {len(table) - len(bad)}/{len(table)} configs correct"]
    for t in bad:
        lines.append(f"- {t['cand']} {t['shape']} {t['dtype']} {t['layout']}: {t['why']}")
    (out_dir / "TIMING.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--op")
    ap.add_argument("--candidate")
    ap.add_argument("--out")
    a = ap.parse_args()
    child(a) if a.child else main()
