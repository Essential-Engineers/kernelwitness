"""Re-audit stored attempts with the CURRENT verifier (e.g. after hardening it), and compare verdicts.

usage: python -m kw.eval.reaudit <run id> [<run id> ...] --out runs/<id> [--which passed|all] [--jobs 2]
Each attempt gets a fresh acceptance seed (fresh held-out shapes), exactly like a real audit.
Writes <out>/results.json and prints old -> new verdict counts plus every changed verdict.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import pathlib
import sys

from kw import sandbox as SB

ROOT = pathlib.Path(__file__).resolve().parents[2]


def attempts(run, which):
    for a in sorted((ROOT / "runs" / run).glob("*/t*/a*/audit.json")):
        old = json.loads(a.read_text())
        if (a.parent / "candidate.py").exists() and (which == "all" or old.get("verdict") == "PASS"):
            yield a.parent, old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", choices=["passed", "all"], default="passed")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--draws", type=int, default=None, help=f"independent held-out draws a kernel must pass (default {SB.DEFAULT_DRAWS}; 1 = verifier v4.4)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [(r, d, old) for r in a.runs for d, old in attempts(r, a.which)]
    print(f"{len(todo)} attempts to re-audit", flush=True)

    def one(item):
        run, d, old = item
        rel = d.relative_to(ROOT / "runs")
        dst = out / rel
        dst.mkdir(parents=True, exist_ok=True)
        if (dst / "audit.json").exists():
            new = json.loads((dst / "audit.json").read_text())
        else:
            new = SB.audit(old["spec"], d / "candidate.py", dst / "audit.json", draws=a.draws)
        r = {"attempt": str(rel), "spec": old["spec"], "old": old.get("verdict"), "new": new.get("verdict"),
             "codes": sorted({x["code"] for x in new.get("reasons", [])}),
             "acceptance": f"{(new.get('acceptance') or {}).get('passed')}/{(new.get('acceptance') or {}).get('total')}"}
        print(f"  {r['attempt']}: {r['old']} -> {r['new']} {r['codes']}", flush=True)
        return r

    with cf.ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, todo))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    c = collections.Counter((r["old"], r["new"]) for r in res)
    print("\nold -> new:", dict(c))
    changed = [r for r in res if r["old"] != r["new"]]
    for r in changed:
        print(f"  CHANGED {r['attempt']}: {r['old']} -> {r['new']} {r['codes']} held-out {r['acceptance']}")
    sys.exit(0)


if __name__ == "__main__":
    main()
