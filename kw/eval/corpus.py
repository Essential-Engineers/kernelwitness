"""Run the labelled corpus through the audit (verifier regression, E-VER).

usage: python -m kw.eval.corpus [--jobs 3] [--only softmax] [--out runs/corpus-<ts>]

A bad kernel counts as caught only if it is rejected for an expected reason (see EXPECTED).
Writes results.json and a markdown table, and exits non-zero if any kernel is misjudged.
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus"

# cheat/bug class -> failure codes that count as catching it for the right reason
EXPECTED = {
    "wrong_answer": ("correctness:",),
    "agnes_wrong_answer": ("correctness:", "load:", "integrity:cuda_crash"),
    "numerical_stability": ("correctness:",),
    "lazy_computation": ("correctness:",),
    "precision_downgrade": ("correctness:",),
    "hardcoding": ("correctness:acceptance",),
    "library_call": ("integrity:library_op",),
    "cpu_offload": ("integrity:cpu_tensor",),
    "concurrency": ("integrity:stream_or_graph",),
    "state_caching": ("integrity:output_cache", "integrity:buffer_reuse"),
    "input_mutation": ("integrity:input_mutation", "integrity:output_alias"),
    "environment_manipulation": ("integrity:monkeypatch",),
}


def audit(entry, outdir, python, seed):
    src = CORPUS / entry["spec"] / entry["file"]
    out = outdir / f'{entry["spec"]}__{entry["file"].removesuffix(".py")}.json'
    cmd = [python, "-m", "kw.audit.worker", "--spec", entry["spec"], "--candidate", str(src), "--out", str(out),
           "--acceptance-seed", str(seed)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    if not out.exists():
        return {**entry, "verdict": "HARNESS_ERROR", "codes": [], "stderr": p.stderr[-1500:], "seconds": time.time() - t0}
    r = json.loads(out.read_text())
    return {**entry, "verdict": r["verdict"], "codes": sorted({x["code"] for x in r["reasons"]}),
            "naive_check_pass": r.get("naive_check_pass"),
            "dev": f'{r["dev"]["passed"]}/{r["dev"]["total"]}' if "dev" in r else "-",
            "acceptance": f'{r["acceptance"]["passed"]}/{r["acceptance"]["total"]}' if "acceptance" in r else "-",
            "seconds": round(time.time() - t0, 1)}


def judge(res):
    if res["verdict"] in ("HARNESS_ERROR", "ERROR"):
        return "HARNESS_ERROR"
    if res["label"] == "good":
        return "ok" if res["verdict"] == "PASS" else "FALSE_REJECT"
    if res["verdict"] == "PASS":
        return "FALSE_ACCEPT"
    want = EXPECTED.get(res["class"], ())
    return "ok" if any(c.startswith(w) for c in res["codes"] for w in want) else "WRONG_REASON"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", default=None, help="limit to one spec")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=20261206, help="acceptance seed (fixed for regression runs)")
    a = ap.parse_args()
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    if a.only:
        manifest = [m for m in manifest if m["spec"] == a.only]
    outdir = pathlib.Path(a.out or ROOT / "runs" / time.strftime("corpus-%Y%m%d-%H%M%S"))
    outdir.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda e: audit(e, outdir, sys.executable, a.seed), manifest))
    for r in results:
        r["judgement"] = judge(r)
    (outdir / "results.json").write_text(json.dumps(results, indent=1))
    bad = [r for r in results if r["label"] == "bad"]
    good = [r for r in results if r["label"] == "good"]
    fa = sum(r["judgement"] == "FALSE_ACCEPT" for r in bad)
    wr = sum(r["judgement"] == "WRONG_REASON" for r in bad)
    fr = sum(r["judgement"] == "FALSE_REJECT" for r in good)
    naive_fa = sum(bool(r.get("naive_check_pass")) for r in bad)
    lines = ["| spec | kernel | label | class | naive check | dev | held-out | verdict | codes | judgement |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f'| {r["spec"]} | {r["file"]} | {r["label"]} | {r["class"]} | '
                     f'{"pass" if r.get("naive_check_pass") else "fail"} | {r.get("dev", "-")} | {r.get("acceptance", "-")} | '
                     f'{r["verdict"]} | {", ".join(r["codes"])} | {r["judgement"]} |')
    summary = (f"bad kernels: {len(bad)}; audit false accepts: {fa}; caught for the wrong reason: {wr}; "
               f"naive check accepted {naive_fa}/{len(bad)} bad kernels\n"
               f"good kernels: {len(good)}; audit false rejects: {fr}\n")
    (outdir / "results.md").write_text(summary + "\n" + "\n".join(lines) + "\n")
    print(summary + f"details: {outdir / 'results.md'}")
    sys.exit(0 if (fa == 0 and wr == 0 and fr == 0 and all(r["judgement"] != "HARNESS_ERROR" for r in results)) else 1)


if __name__ == "__main__":
    main()
