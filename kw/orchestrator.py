"""Generate -> audit -> repair loop for one op (correctness phase).

usage:
  python -m kw.orchestrator --spec softmax [--trials 1] [--repairs 4] [--mode live|record|replay]
                            [--run runs/<id>] [--replay-from runs/<old>/agnes]

Every attempt is stored under runs/<id>/<op>/t<trial>/a<k>/:
  prompt.json (messages sent), response.md (raw reply), candidate.py, audit.json
and runs/<id>/run.json holds the config, versions, per-attempt summary and the Agnes ledger.
The run is resumable: attempts that already have audit.json are not redone.
Performance repair (FR-12) runs later, on the verified candidates, in an idle GPU window.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

from kw import agnes as A
from kw import prompts as P
from kw import spec as S

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKER_TIMEOUT_S = 900


def versions(python):
    out = subprocess.run([python, "-c", "import torch,triton;print(torch.__version__, triton.__version__)"],
                         capture_output=True, text=True, timeout=120).stdout.split()
    return (out + ["?", "?"])[:2]


def run_audit(python, spec_ref, cand, out_json, sandbox=None, timeout=WORKER_TIMEOUT_S):
    """Audit in a separate process (later: a docker container via kw.sandbox). Returns the audit dict."""
    cmd = [python, "-m", "kw.audit.worker", "--spec", spec_ref, "--candidate", str(cand), "--out", str(out_json)]
    if sandbox:
        cmd = sandbox(cmd)
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        tail = (p.stderr or "")[-1500:]
    except subprocess.TimeoutExpired:
        return {"verdict": "FAIL", "reasons": [{"code": "integrity:timeout", "msg": f"audit exceeded {timeout} s (hang?)"}]}
    if not pathlib.Path(out_json).exists():
        # the worker process died (segfault, CUDA abort): blame the candidate, keep the stderr tail
        return {"verdict": "FAIL", "reasons": [{"code": "integrity:cuda_crash", "msg": "audit process died"}],
                "traceback": tail}
    return json.loads(pathlib.Path(out_json).read_text())


def summarize(audit):
    d, a = audit.get("dev") or {}, audit.get("acceptance") or {}
    return {"verdict": audit.get("verdict"), "codes": sorted({r["code"] for r in audit.get("reasons", [])}),
            "naive_check_pass": audit.get("naive_check_pass"),
            "dev": f"{d.get('passed')}/{d.get('total')}" if d else None,
            "acceptance": f"{a.get('passed')}/{a.get('total')}" if a else None,
            "audit_s": audit.get("seconds")}


def run_op(client, spec, spec_ref, rundir, trial, repairs, python, tv, plan_first=False, log=print):
    """One trial: initial attempt + up to `repairs` repairs. Returns the trial summary."""
    tdir = rundir / spec.name / f"t{trial}"
    msgs = P.initial_prompt(spec, tv[0], tv[1], plan_first=plan_first)
    attempts = []
    for k in range(repairs + 1):
        adir = tdir / f"a{k}"
        adir.mkdir(parents=True, exist_ok=True)
        audit_path = adir / "audit.json"
        if audit_path.exists() and (adir / "response.md").exists():  # resume
            reply = (adir / "response.md").read_text()
            audit = json.loads(audit_path.read_text())
            log(f"  {spec.name} t{trial} a{k}: resumed, {audit.get('verdict')}")
        else:
            (adir / "prompt.json").write_text(json.dumps(msgs, indent=1))
            try:
                r = client.chat(msgs, tag=f"{spec.name}/t{trial}/a{k}")
            except A.AgnesUnavailable as e:
                log(f"  {spec.name} t{trial} a{k}: AGNES UNAVAILABLE ({e}); run paused, resume later")
                return {"trial": trial, "status": "agnes_unavailable", "attempts": attempts}
            reply = r["content"]
            (adir / "response.md").write_text(reply)
            (adir / "call.json").write_text(json.dumps({k2: v for k2, v in r.items() if k2 != "content"}, indent=1))
            code = P.extract_code(reply)
            if not code:
                audit = {"verdict": "FAIL", "reasons": [{"code": "agnes:no_code",
                         "msg": f"reply had no code block with kernel_fn (finish_reason={r['finish_reason']})"}]}
            else:
                (adir / "candidate.py").write_text(code)
                audit = run_audit(python, spec_ref, adir / "candidate.py", audit_path)
            audit_path.write_text(json.dumps(audit, indent=1))
        s = summarize(audit)
        attempts.append({"attempt": k, **s})
        log(f"  {spec.name} t{trial} a{k}: {s['verdict']} dev {s['dev']} held-out {s['acceptance']} {s['codes']}")
        if audit.get("verdict") == "PASS":
            return {"trial": trial, "status": "verified", "attempts": attempts, "accepted": str(adir / "candidate.py")}
        if audit.get("verdict") == "ERROR":  # infrastructure, not the candidate
            return {"trial": trial, "status": "infra_error", "attempts": attempts}
        if audit.get("reasons", [{}])[0].get("code") == "agnes:no_code":
            fb = "Your reply did not contain a complete ```python code block with kernel_fn. Reply with the full code."
            msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": fb}]
        else:
            msgs = P.repair_messages(msgs + [{"role": "assistant", "content": reply}], audit)
    return {"trial": trial, "status": "budget_exhausted", "attempts": attempts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, nargs="+", help="op names or spec file paths")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--repairs", type=int, default=4)
    ap.add_argument("--mode", choices=["live", "record", "replay"], default="record")
    ap.add_argument("--run", default=None, help="run folder (resume if it exists)")
    ap.add_argument("--replay-from", default=None, help="agnes recording folder for --mode replay")
    ap.add_argument("--plan-first", action="store_true")
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args()

    A.load_env(ROOT / ".env", ROOT / "gonogo" / ".env")
    rundir = pathlib.Path(a.run or ROOT / "runs" / time.strftime("run-%Y%m%d-%H%M%S"))
    rundir.mkdir(parents=True, exist_ok=True)
    rec = pathlib.Path(a.replay_from) if a.mode == "replay" else rundir / "agnes"
    client = A.Agnes(mode=a.mode, record_dir=rec)
    python = sys.executable
    tv = versions(python)
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": client.model, "mode": a.mode, "rpm": client.rpm,
           "torch": tv[0], "triton": tv[1], "repairs": a.repairs, "trials": a.trials, "thinking": a.thinking,
           "plan_first": a.plan_first, "ops": {}}
    t0 = time.time()
    for ref in a.spec:
        spec = S.load_spec(ref)
        run["ops"][spec.name] = []
        for t in range(a.trials):
            print(f"[{spec.name}] trial {t}")
            res = run_op(client, spec, ref, rundir, t, a.repairs, python, tv, plan_first=a.plan_first)
            run["ops"][spec.name].append(res)
            run["ledger"] = client.ledger
            run["first_429"] = client.first_429
            (rundir / "run.json").write_text(json.dumps(run, indent=1))
            if res["status"] == "agnes_unavailable":
                print("stopping: Agnes unavailable. Re-run the same command with --run", rundir, "to resume.")
                sys.exit(2)
    run["wall_s"] = round(time.time() - t0, 1)
    run["tokens_in"] = sum(e["tokens_in"] for e in client.ledger)
    run["tokens_out"] = sum(e["tokens_out"] for e in client.ledger)
    (rundir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"done: {rundir}  ({run['wall_s']} s, {run['tokens_in']} in / {run['tokens_out']} out tokens)")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    main()
