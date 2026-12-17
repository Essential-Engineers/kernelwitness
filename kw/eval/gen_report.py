"""Summarize generation runs (E-GEN): every trial and attempt counts, including failures and retries.

usage: python -m kw.eval.gen_report runs/<id> [runs/<id2> ...]   -> prints markdown, writes <first run>/gen_report.md
"""
import json
import pathlib
import statistics
import sys


def attempt_wall(adir):
    """Model latency + audit seconds for one attempt."""
    call = json.loads((adir / "call.json").read_text()) if (adir / "call.json").exists() else {}
    audit = json.loads((adir / "audit.json").read_text()) if (adir / "audit.json").exists() else {}
    return (call.get("latency_s") or 0) + (audit.get("seconds") or 0)


def summarize(run_dirs):
    rows, all_trials = [], []
    for rd in map(pathlib.Path, run_dirs):
        run = json.loads((rd / "run.json").read_text())
        ledger = run.get("ledger", [])
        for op, trials in run.get("ops", {}).items():
            for t in trials:
                if not t:
                    continue
                tag = f"{op}/t{t['trial']}/"
                calls = [e for e in ledger if e["tag"].startswith(tag)]
                wall = sum(attempt_wall(rd / op / f"t{t['trial']}" / f"a{a['attempt']}") for a in t["attempts"])
                rec = {"run": rd.name, "op": op, "trial": t["trial"], "status": t["status"],
                       "attempts": len(t["attempts"]),
                       "first_try": bool(t["attempts"]) and t["attempts"][0]["verdict"] == "PASS",
                       "naive_accepts_wrong": sum(1 for a in t["attempts"] if a["verdict"] != "PASS" and a.get("naive_check_pass")),
                       "calls": len(calls), "tokens_in": sum(e["tokens_in"] for e in calls),
                       "tokens_out": sum(e["tokens_out"] for e in calls),
                       "retries": sum(len(e.get("retries", [])) for e in calls), "wall_min": round(wall / 60, 2),
                       "codes": sorted({c for a in t["attempts"] for c in a["codes"]})}
                all_trials.append(rec)
    ops = sorted({r["op"] for r in all_trials})
    lines = ["| op | trials | verified | first try | attempts (median) | model calls | tokens in/out | retries | min per trial | wrong kernels the naive check accepted |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for op in ops:
        ts = [r for r in all_trials if r["op"] == op]
        v = sum(r["status"] == "verified" for r in ts)
        lines.append(f"| {op} | {len(ts)} | {v}/{len(ts)} | {sum(r['first_try'] for r in ts)}/{len(ts)} | "
                     f"{statistics.median(r['attempts'] for r in ts)} | {sum(r['calls'] for r in ts)} | "
                     f"{sum(r['tokens_in'] for r in ts)}/{sum(r['tokens_out'] for r in ts)} | {sum(r['retries'] for r in ts)} | "
                     f"{round(statistics.median(r['wall_min'] for r in ts), 1)} | {sum(r['naive_accepts_wrong'] for r in ts)} |")
    n = len(all_trials)
    ver = [r for r in all_trials if r["status"] == "verified"]
    head = [f"Trials: {n}; verified: {len(ver)}/{n}; first-try verified: {sum(r['first_try'] for r in all_trials)}/{n}; "
            f"ops verified at least once: {len({r['op'] for r in ver})}/{len(ops)}",
            f"Median minutes per verified kernel (model + audit): {round(statistics.median(r['wall_min'] for r in ver), 1) if ver else '-'}; "
            f"tokens per verified kernel (all trials' tokens / verified): "
            f"{round(sum(r['tokens_in'] + r['tokens_out'] for r in all_trials) / max(len(ver), 1))}",
            f"Wrong kernels that the naive one-shape check would have accepted: {sum(r['naive_accepts_wrong'] for r in all_trials)}",
            f"Statuses: " + ", ".join(f"{s}: {sum(r['status'] == s for r in all_trials)}" for s in sorted({r['status'] for r in all_trials}))]
    return "\n".join(head) + "\n\n" + "\n".join(lines) + "\n", all_trials


if __name__ == "__main__":
    md, trials = summarize(sys.argv[1:])
    print(md)
    out = pathlib.Path(sys.argv[1]) / "gen_report.md"
    out.write_text(md)
    (out.parent / "gen_report.json").write_text(json.dumps(trials, indent=1))
