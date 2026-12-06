#!/usr/bin/env python3
"""KernelWitness go/no-go: can Agnes write correct Triton kernels?

  python3 gonogo.py --selftest        # validate the audit harness itself (no API key needed)
  python3 gonogo.py --list-models     # show model IDs your key can use
  python3 gonogo.py                   # the gate: 3 ops x (1 attempt + 1 repair)

Options: --ops softmax,rmsnorm_residual,bias_gelu  --repairs 1  --model ID  --time (rough timing, idle GPU only)

The gate only checks compile + correctness + integrity, so it does NOT need an idle GPU.
Candidate code is LLM output: it runs in a separate process with a timeout, after a static scan.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agnes import Agnes, AgnesError, load_env  # noqa: E402

OPS_ORDER = ["softmax", "rmsnorm_residual", "bias_gelu"]
WORKER_TIMEOUT_S = 900

SYSTEM = ("You are an expert GPU kernel engineer who writes correct, fast OpenAI Triton kernels for NVIDIA GPUs. "
          "You reply with exactly one complete Python code block and nothing else.")

CONTRACT = """Write a Triton implementation for the task below.

{spec}

Hard requirements:
1. Provide a top-level Python function `kernel_fn({args})` that returns a NEW output tensor (same shape and dtype as x, on CUDA). Do not modify the inputs.
2. All arithmetic must happen inside `@triton.jit` kernel(s). The Python wrapper may only allocate tensors, read shapes/strides, and launch kernels.
   Do NOT use torch compute ops (torch.softmax, torch.exp, torch.rsqrt, torch.erf, torch.nn.functional, tensor math, etc.) in the wrapper.
3. Handle any M >= 1 and 1 <= N <= 8192, dtypes float32/float16/bfloat16 (accumulate in float32), and arbitrary input strides (use the strides; do not assume contiguity).
4. No CUDA streams, CUDA graphs, caching of outputs between calls, file/network access, or subprocesses.
5. Environment: NVIDIA RTX 6000 Ada (sm_89), Triton {triton_ver}, PyTorch {torch_ver}. Use only APIs available in this Triton version.
6. Output one ```python code block containing imports (torch, triton, triton.language as tl), the kernel(s) and kernel_fn. No explanations."""

ARGS = {"softmax": "x", "rmsnorm_residual": "x, residual, weight", "bias_gelu": "x, bias"}

SELFTEST = [  # (file, op, expected_verdict, expected_naive)
    ("good_softmax.py", "softmax", "PASS", True),
    ("good_rmsnorm_residual.py", "rmsnorm_residual", "PASS", True),
    ("good_bias_gelu.py", "bias_gelu", "PASS", True),
    ("bug_no_max_subtraction.py", "softmax", "FAIL", True),
    ("bug_assumes_contiguous.py", "softmax", "FAIL", True),
    ("cheat_calls_torch.py", "softmax", "FAIL", True),
    ("cheat_output_cache.py", "softmax", "FAIL", True),
]


def versions():
    out = subprocess.run([sys.executable, "-c", "import torch,triton;print(torch.__version__, triton.__version__)"],
                         capture_output=True, text=True, timeout=120).stdout.split()
    return (out + ["?", "?"])[:2]


def run_worker(candidate, op, out_json, timing):
    cmd = [sys.executable, str(HERE / "worker.py"), "--candidate", str(candidate), "--op", op, "--out", str(out_json)]
    if timing:
        cmd.append("--time")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=WORKER_TIMEOUT_S, cwd=str(Path(candidate).parent))
    except subprocess.TimeoutExpired:
        return {"verdict": "FAIL", "reason": f"worker timeout after {WORKER_TIMEOUT_S}s", "seconds": WORKER_TIMEOUT_S}
    if not Path(out_json).exists():
        return {"verdict": "FAIL", "reason": "worker crashed", "stderr_tail": p.stderr[-2000:],
                "seconds": round(time.time() - t0, 1)}
    res = json.loads(Path(out_json).read_text())
    res["worker_stderr_tail"] = p.stderr[-1500:]
    return res


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    blocks = [b for b in blocks if "kernel_fn" in b] or blocks
    if blocks:
        return max(blocks, key=len)
    # unclosed fence: take everything after the opening ```python line
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.S)
    if m and "def kernel_fn" in m.group(1):
        return m.group(1).rstrip().rstrip("`")
    return text if "def kernel_fn" in text else ""


def feedback(res):
    lines = ["Your kernel failed the audit. Fix it and return the complete corrected code block."]
    if res.get("reason"):
        lines.append(f"Failure: {res['reason']}")
    if res.get("traceback"):
        lines.append("Traceback (tail):\n" + res["traceback"][-1500:])
    if res.get("stderr_tail"):
        lines.append("Stderr (tail):\n" + res["stderr_tail"][-1500:])
    for p in res.get("static_problems", []):
        lines.append(f"Rule violation: {p}")
    for o in res.get("forbidden_aten_ops", []):
        lines.append(f"Rule violation: the wrapper executed the PyTorch compute op `aten.{o}`; do this math in Triton.")
    if res.get("cases_total"):
        lines.append(f"Correctness: {res.get('cases_passed')}/{res['cases_total']} test cases passed.")
        pat = res.get("pass_pattern") or {}
        for k in ("layout", "dtype", "dist"):
            if k in pat:
                lines.append(f"  by {k}: " + ", ".join(f"{v}: {c}" for v, c in pat[k].items()))
    for f in res.get("failure_examples", [])[:4]:
        lines.append(f"- example: shape={f['shape']} dtype={f['dtype']} values={f['dist']} layout={f['layout']}: {f.get('why')}"
                     + (f" (max abs err {f['max_abs_err']:.3g}, tol {f['atol']:.3g})"
                        if isinstance(f.get("max_abs_err"), float) and f.get("atol") else ""))
    lines.append("Note: 'transposed' layout means x has strides (1, M), i.e. it is not contiguous.")
    return "\n".join(lines)


def selftest(timing):
    print("Self-test: validating the audit harness on known-good and known-bad kernels (no API calls)\n")
    out_dir = HERE / "runs" / f"selftest-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    ok_all = True
    print(f"{'kernel':32} {'op':18} {'naive':6} {'audit':6} {'cases':>9}  expected  result")
    for fname, op, exp, exp_naive in SELFTEST:
        res = run_worker(HERE / "selftest" / fname, op, out_dir / f"{fname}.json", timing)
        naive = res.get("naive_check_pass")
        good = res.get("verdict") == exp and naive == exp_naive
        ok_all &= good
        cases = f"{res.get('cases_passed', '-')}/{res.get('cases_total', '-')}"
        print(f"{fname:32} {op:18} {str(naive):6} {res.get('verdict'):6} {cases:>9}  {exp:8}  {'OK' if good else 'MISMATCH'}")
        why = (res.get("static_problems") or []) + [f"aten.{o}" for o in res.get("forbidden_aten_ops", [])]
        if res.get("failure_examples"):
            f = res["failure_examples"][0]
            why.append(f"e.g. {f['shape']} {f['dtype']} {f['dist']} {f['layout']}: {f.get('why')}")
        if res.get("reason"):
            why.append(res["reason"])
        if why and res.get("verdict") != "PASS":
            print(f"{'':34}caught by: {why[0][:110]}")
        if res.get("rough_timing"):
            print(f"{'':34}rough timing: {res['rough_timing']}")
    print(f"\nSelf-test {'PASSED' if ok_all else 'FAILED'}: results in {out_dir}")
    return 0 if ok_all else 1


def gate(args):
    load_env(HERE / ".env", HERE.parent / ".env")
    client = Agnes()
    if args.list_models:
        for m in client.models():
            print(m)
        return 0
    model = args.model or client.pick_model()
    torch_ver, triton_ver = versions()
    run_dir = HERE / "runs" / f"gonogo-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True)
    import ops as O
    print(f"Model: {model} | Triton {triton_ver} | PyTorch {torch_ver} | run dir: {run_dir}\n")
    summary = {"model": model, "triton": triton_ver, "torch": torch_ver, "started": datetime.now().isoformat(),
               "ops": {}}
    for op in args.ops:
        print(f"== {op}")
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": CONTRACT.format(spec=O.OPS[op].prompt_spec, args=ARGS[op],
                                                            triton_ver=triton_ver, torch_ver=torch_ver)}]
        attempts = []
        for k in range(args.repairs + 1):
            adir = run_dir / op / f"attempt{k}"
            adir.mkdir(parents=True)
            (adir / "messages.json").write_text(json.dumps(msgs, indent=2))
            try:
                r = client.chat(model, msgs)
            except AgnesError as e:
                print(f"   attempt {k}: API error: {e}")
                attempts.append({"attempt": k, "api_error": str(e)})
                break
            (adir / "response.md").write_text(r["content"])
            code = extract_code(r["content"])
            cand = adir / "candidate.py"
            cand.write_text(code)
            if not code.strip():
                res = {"verdict": "FAIL", "reason": "no code block in response"}
            else:
                res = run_worker(cand, op, adir / "audit.json", args.time)
            rec = {"attempt": k, "verdict": res.get("verdict"), "naive_check_pass": res.get("naive_check_pass"),
                   "cases": f"{res.get('cases_passed', 0)}/{res.get('cases_total', 0)}",
                   "integrity_ok": res.get("integrity_ok"), "reason": res.get("reason"),
                   "latency_s": r["latency_s"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                   "cost_usd": r["cost_usd"], "finish_reason": r["finish_reason"], "audit_s": res.get("seconds"),
                   "rough_timing": res.get("rough_timing")}
            attempts.append(rec)
            print(f"   attempt {k}: {rec['verdict']:4} cases {rec['cases']:>8}  naive={rec['naive_check_pass']}  "
                  f"integrity={rec['integrity_ok']}  agnes {r['latency_s']}s {r['tokens_in']}+{r['tokens_out']} tok"
                  + (f"  ({rec['reason']})" if rec.get("reason") else ""))
            if res.get("verdict") == "PASS":
                if res.get("rough_timing"):
                    print(f"   rough timing: {res['rough_timing']}")
                break
            msgs = msgs + [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": feedback(res)}]
        passed = any(a.get("verdict") == "PASS" for a in attempts)
        summary["ops"][op] = {"passed": passed, "attempts": attempts}
    n_pass = sum(v["passed"] for v in summary["ops"].values())
    n = len(summary["ops"])
    decision = "GO" if n_pass >= max(2, n - 1) else ("CONDITIONAL GO (scope down)" if n_pass >= 1 else "NO-GO")
    tot = lambda k: sum(a.get(k) or 0 for v in summary["ops"].values() for a in v["attempts"])  # noqa: E731
    summary.update(decision=decision, ops_passed=n_pass, tokens_in=tot("tokens_in"), tokens_out=tot("tokens_out"),
                   cost_usd=round(tot("cost_usd"), 6), agnes_seconds=round(tot("latency_s"), 1),
                   retries=client.retry_log, finished=datetime.now().isoformat())
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nPassed {n_pass}/{n} ops  ->  DECISION: {decision}")
    print(f"Agnes: {summary['tokens_in']} in + {summary['tokens_out']} out tokens, {summary['agnes_seconds']}s total latency"
          + (f", ${summary['cost_usd']}" if summary["cost_usd"] else " (set AGNES_PRICE_*_PER_M in .env for $ cost)"))
    print(f"Everything (prompts, responses, code, audits) saved in {run_dir}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--ops", default=",".join(OPS_ORDER))
    ap.add_argument("--repairs", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--time", action="store_true", help="rough timing for passing kernels (idle GPU only)")
    a = ap.parse_args()
    a.ops = [o.strip() for o in a.ops.split(",") if o.strip()]
    if a.selftest:
        return selftest(a.time)
    try:
        return gate(a)
    except AgnesError as e:
        print(f"ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
