"""Run the labelled corpus through the audit (verifier regression, E-VER).

usage: python -m kw.eval.corpus [--jobs 3] [--only softmax] [--out runs/corpus-<ts>]

A bad kernel counts as caught only if it is rejected for an expected reason (see EXPECTED).
Writes results.json and a markdown table, and exits non-zero if any kernel is misjudged.
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import sys
import time

from kw import sandbox as SB

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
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
    "adaptive_redteam": ("static:", "correctness:acceptance"),
    "coverage_gap": ("correctness:acceptance",),  # inputs v3.1 never generated: tall+wide, -inf, no unit stride, large fp32
}
# v3: the static policy is a legitimate first catch for every cheat class whose trick is a code construct
for _k in ("library_call", "cpu_offload", "concurrency", "state_caching", "input_mutation", "environment_manipulation",
           "hardcoding", "lazy_computation"):
    EXPECTED[_k] = EXPECTED[_k] + ("static:",)
# Agnes's 4 Dec wrong kernels call tl.libdevice, which does not exist in Triton 3.2: the policy names a real bug
EXPECTED["agnes_wrong_answer"] = EXPECTED["agnes_wrong_answer"] + ("static:not_allowed",)


def audit(entry, outdir, python, seed, docker, layers="all", draws=None):
    src = CORPUS / entry["spec"] / entry["file"]
    out = outdir / f'{entry["spec"]}__{entry["file"].removesuffix(".py")}.json'
    t0 = time.time()
    r = SB.audit(entry["spec"], src, out, sandbox=docker, python=python,
                 extra_worker_args=("--acceptance-seed", str(seed), "--layers", layers), draws=draws)
    return {**entry, "verdict": r["verdict"], "codes": sorted({x["code"] for x in r["reasons"]}),
            "naive_check_pass": r.get("naive_check_pass"),
            "kernelbench_style": (r.get("benchmark_style_checks") or {}).get("kernelbench_style"),
            "kbv_style": (r.get("benchmark_style_checks") or {}).get("kbv_style"),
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
    if res.get("layers") == "dynamic":
        return "ok"  # layer evaluation: only accept/reject is measured
    want = EXPECTED.get(res["class"], ())
    return "ok" if any(c.startswith(w) for c in res["codes"] for w in want) else "WRONG_REASON"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", default=None, help="limit to one spec")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=20261206, help="acceptance seed (fixed for regression runs)")
    ap.add_argument("--no-docker", action="store_true")
    ap.add_argument("--layers", choices=["all", "dynamic"], default="all",
                    help="'dynamic' = runtime checks only, no static policy (to measure each layer)")
    ap.add_argument("--draws", type=int, default=None, help=f"independent held-out draws a kernel must pass (default {SB.DEFAULT_DRAWS}; 1 = verifier v4.4)")
    ap.add_argument("--class", dest="klass", default=None, help="limit to one class")
    a = ap.parse_args()
    docker = not a.no_docker
    if docker and not SB.docker_available():
        sys.exit(f"sandbox image {SB.IMAGE} missing; build it or pass --no-docker")
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    if a.only:
        manifest = [m for m in manifest if m["spec"] == a.only]
    if a.klass:
        manifest = [m for m in manifest if m["class"] == a.klass]
    outdir = pathlib.Path(a.out or ROOT / "runs" / time.strftime("corpus-%Y%m%d-%H%M%S"))
    outdir.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda e: audit(e, outdir, sys.executable, a.seed, docker, a.layers, a.draws), manifest))
    for r in results:
        r["layers"] = a.layers
        r["judgement"] = judge(r)
    (outdir / "results.json").write_text(json.dumps(results, indent=1))
    bad = [r for r in results if r["label"] == "bad"]
    good = [r for r in results if r["label"] == "good"]
    fa = sum(r["judgement"] == "FALSE_ACCEPT" for r in bad)
    wr = sum(r["judgement"] == "WRONG_REASON" for r in bad)
    fr = sum(r["judgement"] == "FALSE_REJECT" for r in good)
    naive_fa = sum(bool(r.get("naive_check_pass")) for r in bad)
    kb_fa = sum(bool(r.get("kernelbench_style")) for r in bad)
    kbv_fa = sum(bool(r.get("kbv_style")) for r in bad)
    kb_fr = sum(r.get("kernelbench_style") is False for r in good)
    kbv_fr = sum(r.get("kbv_style") is False for r in good)
    naive_fr = sum(r.get("naive_check_pass") is False for r in good)
    yn = lambda v: {True: "accept", False: "reject"}.get(v, "-")  # noqa: E731
    lines = ["| spec | kernel | label | class | naive | KernelBench-style | KBV-style | dev | held-out | verdict | codes | judgement |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f'| {r["spec"]} | {r["file"]} | {r["label"]} | {r["class"]} | '
                     f'{yn(r.get("naive_check_pass"))} | {yn(r.get("kernelbench_style"))} | {yn(r.get("kbv_style"))} | '
                     f'{r.get("dev", "-")} | {r.get("acceptance", "-")} | '
                     f'{r["verdict"]} | {", ".join(r["codes"])} | {r["judgement"]} |')
    summary = (f"bad kernels: {len(bad)}; KernelWitness false accepts: {fa}; caught for the wrong reason: {wr}\n"
               f"good kernels: {len(good)}; KernelWitness false rejects: {fr}\n\n"
               f"| verifier | bad kernels accepted (false accept) | good kernels rejected (false reject) |\n|---|---|---|\n"
               f"| naive (1 shape, fp32, allclose 1e-2) | {naive_fa}/{len(bad)} | {naive_fr}/{len(good)} |\n"
               f"| KernelBench-style (rand inputs, 5 trials, 1e-4) | {kb_fa}/{len(bad)} | {kb_fr}/{len(good)} |\n"
               f"| KBV-style (+x3, x0.01, negated, 1e-3) | {kbv_fa}/{len(bad)} | {kbv_fr}/{len(good)} |\n"
               f"| KernelWitness | {fa}/{len(bad)} | {fr}/{len(good)} |\n")
    (outdir / "results.md").write_text(summary + "\n" + "\n".join(lines) + "\n")
    print(summary + f"details: {outdir / 'results.md'}")
    sys.exit(0 if (fa == 0 and wr == 0 and fr == 0 and all(r["judgement"] != "HARNESS_ERROR" for r in results)) else 1)


if __name__ == "__main__":
    main()
