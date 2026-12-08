"""Re-time perf-repair rounds whose kernel PASSED the audit but whose timing was disturbed by other GPU jobs.

usage: python -m kw.eval.retime runs/perf-2 --out runs/perf-2-retime [--wait-min 120]
For each op, candidates are timed in round order against the op's current best (the kept version of the perf run),
with the same acceptance rule as kw.perf (faster beyond noise on some config, no config > 5% slower). An accepted
candidate becomes the incumbent for the later ones. New timings go to timing_retime.json (the disturbed timing.json
stays as it was); a newly kept version also gets a standalone timing_final.json. Writes <out>/perf.json in the
kw.perf format, so `timing_report final ... --perf runs/perf-1 runs/perf-2 runs/perf-2-retime` picks the result up.
"""
import argparse
import json
import pathlib
import sys

from kw import perf as PF
from kw import report as R
from kw.audit import static as ST

NOT_JUDGED = "timing not valid on a quiet GPU"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("perf_run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="default")
    ap.add_argument("--wait-min", type=float, default=120)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pj = json.loads((pathlib.Path(a.perf_run) / "perf.json").read_text())
    res = {"source_run": a.perf_run, "ops": {}}
    for op, r in pj["ops"].items():
        todo = [x for x in r.get("rounds", []) if x.get("verdict") == "PASS" and x.get("why") == NOT_JUDGED]
        best = pathlib.Path(r["best"])
        entry = {"op": op, "source": str(best), "best": None, "rounds": []}
        for x in todo:
            rdir = pathlib.Path(a.perf_run) / op / f"r{x['round']}"
            cand = rdir / "candidate.py"
            if ST.is_fatal(ST.scan(cand.read_text())):  # verifier moved on since the audit: do not time
                entry["rounds"].append({"round": x["round"], "accepted": False, "why": "now rejected by the static policy"})
                print(f"  {op} r{x['round']}: now rejected by the static policy; skipped", flush=True)
                continue
            t = PF.timed(rdir, best / "candidate.py", a.configs, a.wait_min, print, out_name="timing_retime.json")
            ok, why = PF.accept(t)
            entry["rounds"].append({"round": x["round"], "incumbent": str(best), "accepted": ok, "why": why,
                                    "timing": PF.summary_row(t)})
            print(f"  {op} r{x['round']} vs {best.name}: {'ACCEPTED' if ok else 'rejected'}: {why}", flush=True)
            if ok:
                best = rdir
                entry["best"] = str(rdir)
        if entry["best"]:
            ft = PF.timed(best, None, a.configs, a.wait_min, print, out_name="timing_final.json")
            entry["final"] = PF.summary_row(ft)
            R.write(best)
        res["ops"][op] = entry
        (out / "perf.json").write_text(json.dumps(res, indent=1))
    print(f"done: {out}")
    sys.exit(0)


if __name__ == "__main__":
    main()
