"""E-GEN timing: time verified kernels (sandboxed, quiet GPU only) and print the speed table.

usage:
  python -m kw.eval.timing_report time runs/<id> [runs/<id2> ...] [--per-op 1] [--wait-min 600]
      times the first --per-op verified trials of every op (skips attempts that already have a valid timing.json)
  python -m kw.eval.timing_report table <attempt dirs or runs/<id> ...> [--file timing.json]
      prints the markdown table from existing timing files
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

from kw import measure as M


def verified_attempts(run, per_op):
    rj = json.loads((pathlib.Path(run) / "run.json").read_text())
    out = []
    for op, trials in rj["ops"].items():
        acc = [pathlib.Path(t["accepted"]).parent for t in sorted(trials, key=lambda t: t["trial"]) if t.get("accepted")]
        out += acc[:per_op]
    return out


def wait_quiet(max_min):
    t_end = time.time() + max_min * 60
    while True:
        g = M.idle_gate()
        if g["condition"] != "contended":
            return True
        if time.time() > t_end:
            return False
        print(f"  GPU busy (utilization {g['util_samples'][-3:]}); waiting", flush=True)
        time.sleep(120)


def cmd_time(a):
    todo = [d for r in a.runs for d in verified_attempts(r, a.per_op)]
    print(f"{len(todo)} verified kernels to time")
    for d in todo:
        tj = d / "timing.json"
        if tj.exists():
            t = json.loads(tj.read_text())
            if t.get("valid") and not t.get("contended"):
                print(f"  {d}: already timed")
                continue
        for attempt in range(3):
            if not wait_quiet(a.wait_min):
                sys.exit("GPU stayed busy; stopping (re-run to resume)")
            try:
                t = M.measure(d, config_set=a.configs)
            except SystemExit as e:
                print(f"  {d}: {str(e)[:200]}")
                continue
            if t["valid"] or not t.get("disturbed_configs"):
                break
            print(f"  {d}: disturbed by another job; re-timing")
        print(f"  {d}: {'valid' if t.get('valid') else 'INVALID'} ({t.get('gpu_condition')})", flush=True)


def gm(xs):
    xs = [x for x in xs if x]
    return statistics.geometric_mean(xs) if xs else None


def rows_for(paths, fname):
    for p in paths:
        p = pathlib.Path(p)
        dirs = verified_attempts(p, 99) if (p / "run.json").exists() else [p]
        for d in dirs:
            f = d / fname
            if f.exists():
                yield d, json.loads(f.read_text())


def cmd_table(a):
    print("| op | kernel | GPU | fp16 | bf16 | fp32 | fp16 4096x1024 | fp16 transposed | best % of peak | vs Liger (geomean) | valid |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    contig, transp = [], []
    for d, t in rows_for(a.paths, a.file):
        cells = {}
        for c in t["configs"]:
            key = (c["dtype"], c["layout"], c["shape"]["M"])
            cells[key] = c
        def v(dt, lay, m=16384):
            c = cells.get((dt, lay, m))
            if not c:
                return "-"
            if not c.get("correct"):
                return "WRONG"
            s = c["speedup"]["vs_compile"]
            verdict = M.verdict_from_blocks(c["vs_compile_blocks"]) if c.get("vs_compile_blocks") else ""
            return f"{s:.2f}x" + ("~" if verdict == "within noise" else "")
        ok = [c for c in t["configs"] if c.get("correct")]
        for c in ok:
            (transp if c["layout"] == "transposed" else contig).append(c["speedup"]["vs_compile"])
        peak = max((c["variants"]["candidate"].get("pct_peak") or 0) for c in ok) if ok else 0
        lig = gm([c["speedup"].get("vs_liger") for c in ok])
        print(f"| {t['op']} | {d.parent.name}/{d.name} | {t['gpu_condition']} | {v('float16', 'contiguous')} | "
              f"{v('bfloat16', 'contiguous')} | {v('float32', 'contiguous')} | {v('float16', 'contiguous', 4096)} | "
              f"{v('float16', 'transposed')} | {peak}% | {f'{lig:.2f}x' if lig else '-'} | {t['valid']} |")
    if contig:
        print(f"\nspeed vs torch.compile (geomean): contiguous {gm(contig):.2f}x over {len(contig)} configs; "
              f"transposed {gm(transp):.2f}x over {len(transp)} configs" if transp else "")
    print("(x = torch.compile time / kernel time, >1 is faster; ~ = within the 3% noise band)")


def best_kernel_dirs(runs, perf_runs):
    """One kernel per op: the kept perf-repair version if there is one, else the first verified trial."""
    chosen = {}
    for r in runs:
        rj = json.loads((pathlib.Path(r) / "run.json").read_text())
        for op, trials in rj["ops"].items():
            acc = [pathlib.Path(t["accepted"]).parent for t in sorted(trials, key=lambda t: t["trial"]) if t.get("accepted")]
            if acc and op not in chosen:
                chosen[op] = acc[0]
    for pr in perf_runs:
        pj = json.loads((pathlib.Path(pr) / "perf.json").read_text())
        for op, r in pj["ops"].items():
            if r.get("best") and not r["best"].endswith("/r0"):
                chosen[op] = pathlib.Path(r["best"])
            elif "perf-" in str(r.get("source", "")):  # a later perf run started from an earlier kept version
                chosen[op] = pathlib.Path(r["source"])
    return chosen


def cmd_final(a):
    chosen = best_kernel_dirs(a.runs, a.perf)
    print("| op | kernel | fp16 contiguous vs compile | vs best baseline | fp16 transposed vs compile | vs best baseline (which) | % of peak (contig / transp) |")
    print("|---|---|---|---|---|---|---|")
    allc, allt, allcb, alltb = [], [], [], []
    for op, d in sorted(chosen.items()):
        f = next((d / x for x in ("timing_final.json", "timing.json") if (d / x).exists()), None)
        if not f:
            print(f"| {op} | {d} | not timed | | | | |")
            continue
        t = json.loads(f.read_text())
        cells = {(c["dtype"], c["layout"], c["shape"]["M"]): c for c in t["configs"] if c.get("correct")}

        def best(c):
            v = c["variants"]
            base = {k: v[k]["median_ms"] for k in ("eager", "compile", "compile_max_autotune", "liger") if k in v}
            k = min(base, key=base.get)
            return base[k] / v["candidate"]["median_ms"], k
        row = []
        for lay, acc, accb in (("contiguous", allc, allcb), ("transposed", allt, alltb)):
            c = cells.get(("float16", lay, 16384))
            if not c:
                row += ["-", "-"]
                continue
            b, k = best(c)
            acc.append(c["speedup"]["vs_compile"])
            accb.append(b)
            row += [f"{c['speedup']['vs_compile']:.2f}x", f"{b:.2f}x ({k})"]
        pk = [cells.get(("float16", l, 16384), {}).get("variants", {}).get("candidate", {}).get("pct_peak", "-")
              for l in ("contiguous", "transposed")]
        src = "perf-repaired" if "perf-" in str(d) else "first verified"
        print(f"| {op} | {src} | {row[0]} | {row[1]} | {row[2]} | {row[3]} | {pk[0]}% / {pk[1]}% |")
    print(f"\ngeomean over {len(allc)} ops, fp16 16384x4096: contiguous {gm(allc):.2f}x vs compile, {gm(allcb):.2f}x vs best "
          f"baseline; transposed {gm(allt):.2f}x vs compile, {gm(alltb):.2f}x vs best baseline")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("runs", nargs="+")
    t.add_argument("--per-op", type=int, default=1)
    t.add_argument("--configs", default="default", choices=sorted(M.CONFIGS))
    t.add_argument("--wait-min", type=float, default=600)
    tb = sub.add_parser("table")
    tb.add_argument("paths", nargs="+")
    tb.add_argument("--file", default="timing.json")
    fi = sub.add_parser("final", help="one kernel per op (perf-repaired if kept), vs compile and vs the best baseline")
    fi.add_argument("runs", nargs="+")
    fi.add_argument("--perf", nargs="*", default=[])
    a = ap.parse_args()
    {"time": cmd_time, "table": cmd_table, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
