"""Generate -> audit -> repair loop for one op (correctness phase).

usage:
  python -m kw.orchestrator --spec softmax [--trials 1] [--repairs 4] [--mode live|record|replay]
                            [--run runs/<id>] [--replay-from runs/<old>/recording]

Every attempt is stored under runs/<id>/<op>/t<trial>/a<k>/:
  prompt.json (messages sent), response.md (raw reply), candidate.py, audit.json
and runs/<id>/run.json holds the config, versions, per-attempt summary and the model-call ledger.
The run is resumable: attempts that already have audit.json are not redone.
Performance repair runs later, on the verified candidates, in an idle GPU window.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

from kw import llm as A
from kw import prompts as P
from kw import report as R
from kw import sandbox as SB
from kw import spec as S

ROOT = pathlib.Path(__file__).resolve().parents[1]


def versions(python):
    out = subprocess.run([python, "-c", "import torch,triton;print(torch.__version__, triton.__version__)"],
                         capture_output=True, text=True, timeout=120).stdout.split()
    return (out + ["?", "?"])[:2]


def summarize(audit):
    d, a = audit.get("dev") or {}, audit.get("acceptance") or {}
    return {"verdict": audit.get("verdict"), "codes": sorted({r["code"] for r in audit.get("reasons", [])}),
            "naive_check_pass": audit.get("naive_check_pass"),
            "dev": f"{d.get('passed')}/{d.get('total')}" if d else None,
            "acceptance": f"{a.get('passed')}/{a.get('total')}" if a else None,
            "audit_s": audit.get("seconds")}


MINIMAL_FEEDBACK = "Your kernel failed the audit. Fix it and return the complete corrected code block."


def run_op(client, spec, spec_ref, rundir, trial, repairs, python, tv, plan_first=False, log=print, docker=True,
           hint="", feedback="full", acceptance_seed=None, draws=None):
    """feedback="minimal" is the feedback ablation: same loop, but no audit evidence goes back to the model."""
    """One trial: initial attempt + up to `repairs` repairs. Returns the trial summary."""
    tdir = rundir / spec.name / f"t{trial}"
    msgs = P.initial_prompt(spec, tv[0], tv[1], plan_first=plan_first, hint=hint)
    attempts = []
    seen_code, failures, restarts = set(), [], 0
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
                r = client.chat(msgs, tag=f"{spec.name}/t{trial}/a{k}", thinking=getattr(client, "thinking", None))
            except A.LLMUnavailable as e:
                log(f"  {spec.name} t{trial} a{k}: MODEL API UNAVAILABLE ({e}); run paused, resume later")
                return {"trial": trial, "status": "model_unavailable", "attempts": attempts}
            reply = r["content"]
            (adir / "response.md").write_text(reply)
            (adir / "call.json").write_text(json.dumps({k2: v for k2, v in r.items() if k2 != "content"}, indent=1))
            code = P.extract_code(reply)
            if code and hashlib.sha256(code.encode()).hexdigest() in seen_code:
                (adir / "candidate.py").write_text(code)
                audit = {"verdict": "FAIL", "reasons": [{"code": "model:repeated_code",
                         "msg": "identical to an earlier attempt in this trial"}]}
            elif not code:
                audit = {"verdict": "FAIL", "reasons": [{"code": "model:no_code",
                         "msg": f"reply had no code block with kernel_fn (finish_reason={r['finish_reason']})"}]}
            else:
                (adir / "candidate.py").write_text(code)
                extra = ("--acceptance-seed", str(acceptance_seed)) if acceptance_seed is not None else ()
                audit = SB.audit(spec_ref, adir / "candidate.py", audit_path, sandbox=docker, python=python,
                                 extra_worker_args=extra, draws=draws)
            audit_path.write_text(json.dumps(audit, indent=1))
        if (adir / "candidate.py").exists():
            seen_code.add(hashlib.sha256((adir / "candidate.py").read_text().encode()).hexdigest())
        s = summarize(audit)
        attempts.append({"attempt": k, **s})
        log(f"  {spec.name} t{trial} a{k}: {s['verdict']} dev {s['dev']} held-out {s['acceptance']} {s['codes']}")
        if audit.get("verdict") == "PASS":
            R.write(adir)
            return {"trial": trial, "status": "verified", "attempts": attempts, "accepted": str(adir / "candidate.py")}
        if audit.get("verdict") == "ERROR":  # infrastructure, not the candidate
            return {"trial": trial, "status": "infra_error", "attempts": attempts}
        first_code = (audit.get("reasons") or [{}])[0].get("code")
        if first_code != "model:repeated_code":
            failures.append(P.failure_summary(audit))
        prev = attempts[-2] if len(attempts) >= 2 else None
        stuck = first_code == "model:repeated_code" or (
            prev is not None and (prev["dev"], prev["acceptance"], prev["codes"]) == (s["dev"], s["acceptance"], s["codes"]))
        if stuck and restarts < 2:
            restarts += 1
            log(f"  {spec.name} t{trial} a{k}: stuck (same result as the previous attempt); restarting the conversation")
            msgs = (P.restart_messages(spec, tv[0], tv[1], failures, hint=hint) if feedback == "full"
                    else P.initial_prompt(spec, tv[0], tv[1], hint=hint))
        elif first_code == "model:no_code":
            fb = "Your reply did not contain a complete ```python code block with kernel_fn. Reply with the full code."
            msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": fb}]
        elif feedback == "minimal":
            msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": MINIMAL_FEEDBACK}]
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
    ap.add_argument("--replay-from", default=None, help="recording folder for --mode replay (runs/<id>/recording)")
    ap.add_argument("--plan-first", action="store_true")
    ap.add_argument("--thinking", choices=["on", "off"], default=None,
                    help="send enable_thinking (vLLM/SGLang); default: send nothing. The published runs used off")
    ap.add_argument("--no-docker", action="store_true", help="dev only: run candidates unsandboxed")
    ap.add_argument("--feedback", choices=["full", "minimal"], default="full",
                    help="minimal = feedback ablation: no audit evidence in repair prompts")
    ap.add_argument("--hint", default="", help="reviewer hint added to the first prompt (revise)")
    ap.add_argument("--first-trial", type=int, default=0, help="trial index to start at (revise adds a new trial)")
    ap.add_argument("--draws", type=int, default=None, help=f"independent held-out draws a kernel must pass (default {SB.DEFAULT_DRAWS}; 1 = verifier v4.4)")
    ap.add_argument("--acceptance-seed", type=int, default=None,
                    help="regression only: fixed held-out seed (default: fresh per audit)")
    a = ap.parse_args()
    docker = not a.no_docker
    if docker and not SB.docker_available():
        sys.exit(f"sandbox image {SB.IMAGE} not found: build it with `docker build -t {SB.IMAGE} docker`, "
                 "or pass --no-docker for an unsandboxed dev run")
    if not docker:
        print("\033[31mWARNING: candidates run UNSANDBOXED (--no-docker). Results are labelled 'unsandboxed'.\033[0m")

    A.load_env(ROOT / ".env")
    rundir = pathlib.Path(a.run or ROOT / "runs" / time.strftime("run-%Y%m%d-%H%M%S"))
    rundir.mkdir(parents=True, exist_ok=True)
    rec = pathlib.Path(a.replay_from) if a.mode == "replay" else rundir / "recording"
    client = A.LLMClient(mode=a.mode, record_dir=rec)
    client.thinking = {"on": True, "off": False}.get(a.thinking)
    python = sys.executable
    tv = versions(python)
    old = json.loads((rundir / "run.json").read_text()) if (rundir / "run.json").exists() else {}
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": client.model, "mode": a.mode, "rpm": client.rpm,
           "torch": tv[0], "triton": tv[1], "repairs": a.repairs, "trials": a.trials, "thinking": a.thinking or "not sent",
           "plan_first": a.plan_first, "feedback": a.feedback, "sandbox": "docker" if docker else "unsandboxed", "ops": old.get("ops", {}),
           "hints": old.get("hints", []) + ([a.hint] if a.hint else []),
           "acceptance_seed": a.acceptance_seed if a.acceptance_seed is not None else "fresh per audit",
           "verifier": SB.VERIFIER if (a.draws or SB.DEFAULT_DRAWS) > 1 else "v4.4", "draws": a.draws or SB.DEFAULT_DRAWS}
    client.ledger.extend(old.get("ledger", []))
    t0 = time.time()
    for ref in a.spec:
        spec = S.load_spec(ref)
        S.validate_spec(spec)
        run["ops"].setdefault(spec.name, [])
        for t in range(a.first_trial, a.first_trial + a.trials):
            print(f"[{spec.name}] trial {t}")
            try:
                res = run_op(client, spec, ref, rundir, t, a.repairs, python, tv, plan_first=a.plan_first, docker=docker,
                             hint=a.hint, feedback=a.feedback, acceptance_seed=a.acceptance_seed,
                             draws=a.draws)
            except A.LLMFatal as e:
                (rundir / "run.json").write_text(json.dumps(run, indent=1))
                hint = (" A recorded repair only replays if this audit gives the same feedback: pass the"
                        " --acceptance-seed recorded in the attempt's audit.json, and --draws 1 for recordings"
                        " made before verifier v4.5." if a.mode == "replay" else "")
                sys.exit(f"stopping: {e}.{hint}")
            run["ops"][spec.name].append(res)
            run["ledger"] = client.ledger
            run["first_429"] = client.first_429
            (rundir / "run.json").write_text(json.dumps(run, indent=1))
            if res["status"] == "model_unavailable":
                print("stopping: model API unavailable. Re-run the same command with --run", rundir, "to resume.")
                sys.exit(2)
    run["wall_s"] = round(time.time() - t0, 1)
    run["tokens_in"] = sum(e["tokens_in"] for e in client.ledger)
    run["tokens_out"] = sum(e["tokens_out"] for e in client.ledger)
    (rundir / "run.json").write_text(json.dumps(run, indent=1))
    print(f"done: {rundir}  ({run['wall_s']} s, {run['tokens_in']} in / {run['tokens_out']} out tokens)")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    main()
