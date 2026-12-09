"""KernelWitness review bench: a local web app over the generate -> audit -> repair loop (FR-61, FR-63, FR-16).

run:  python -m kw.server [--port 8765]        then open http://127.0.0.1:8765
      (make ui does the same; make ui-build rebuilds the frontend in web/ into kw/ui_dist/)

The server never imports torch and never runs a candidate itself: runs, audits and exports are subprocesses
(kw.orchestrator, kw.export), and audits run in the Docker sandbox exactly as on the command line.
It binds to 127.0.0.1 by default. It has no login: anyone who can reach the port can start runs on this GPU.

Logic lives in plain functions (testable without HTTP); the Starlette app at the bottom is a thin layer.
Every decision (approve / reject / revise) is appended to runs/<id>/decisions.jsonl.
"""
import argparse
import ast
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

from kw import report as R
from kw import sandbox as SB
from kw.demo import DEMO_SEED

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SPECS = ROOT / "kw" / "specs"
DEMO_RECORDING = ROOT / "demo" / "recording"
DIST = pathlib.Path(__file__).resolve().parent / "ui_dist"
PY = str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv" / "bin" / "python").exists() else sys.executable
UI_PREFIXES = ("ui-", "demo-")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
TRIAL, ATTEMPT = re.compile(r"^t\d{1,3}$"), re.compile(r"^a\d{1,3}$")
PROCS = {}  # run id -> Popen of the orchestrator started from this server


class BenchError(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


# ------------------------------------------------------------------ paths (never trust a path from the client)
def run_dir(rid):
    if not isinstance(rid, str) or not NAME.match(rid):
        raise BenchError("unknown run", 404)
    d = (RUNS / rid).resolve()
    if d.parent != RUNS.resolve() or not d.is_dir():
        raise BenchError("unknown run", 404)
    return d


def attempt_dir(rid, op, trial, attempt):
    d = run_dir(rid)
    if not (isinstance(op, str) and NAME.match(op) and TRIAL.match(str(trial)) and ATTEMPT.match(str(attempt))):
        raise BenchError("unknown attempt", 404)
    a = (d / op / trial / attempt).resolve()
    if d not in a.parents or not (a / "audit.json").exists():
        raise BenchError("unknown attempt", 404)
    return a


def _json(p, default=None):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------ catalogue
def list_ops():
    """Built-in op specs, read with ast (no torch import): name, first line of the task, argument names."""
    out = []
    for p in sorted(SPECS.glob("*.py")):
        if p.name.startswith("_"):
            continue
        cls = next((n for n in ast.parse(p.read_text()).body if isinstance(n, ast.ClassDef)), None)
        if not cls:
            continue
        fields = {}
        for st in cls.body:
            if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name):
                try:
                    fields[st.targets[0].id] = ast.literal_eval(st.value)
                except ValueError:
                    pass
        task = fields.get("task", "")
        out.append({"name": fields.get("name", p.stem), "title": task.split("\n")[0].strip(), "task": task})
    return out


def recordings():
    """Agnes recordings that replay can use: the shipped demo first, then recordings made by earlier runs."""
    recs = []
    if DEMO_RECORDING.exists():
        recs.append({"id": "demo", "label": "Shipped demo: SwiGLU, 2 attempts", "op": "swiglu"})
    for d in sorted(RUNS.glob("*/agnes"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]:
        recs.append({"id": d.parent.name, "label": f"Recorded in run {d.parent.name}", "op": None})
    return recs


def status():
    agnes_key = bool(os.environ.get("AGNES_API_KEY")) or any(
        "AGNES_API_KEY" in (p.read_text() if p.exists() else "") for p in (ROOT / ".env", ROOT / "gonogo" / ".env"))
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10).stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        gpu = None
    return {"agnes_key": agnes_key, "sandbox": SB.docker_available(), "sandbox_image": SB.IMAGE, "gpu": gpu,
            "model": os.environ.get("AGNES_MODEL") or "agnes-3.0-flash"}


# ------------------------------------------------------------------ runs
def _attempts(d):
    out = {}
    for a in sorted(d.glob("*/t*/a*/audit.json"), key=lambda p: (p.parts[-4], int(p.parts[-3][1:]), int(p.parts[-2][1:]))):
        audit = _json(a, {})
        dev, acc = audit.get("dev") or {}, audit.get("acceptance") or {}
        op, t, k = a.parts[-4], a.parts[-3], a.parts[-2]
        out.setdefault(op, {}).setdefault(t, []).append({
            "attempt": k, "verdict": audit.get("verdict"),
            "dev": [dev.get("passed"), dev.get("total")] if dev else None,
            "acceptance": [acc.get("passed"), acc.get("total")] if acc else None,
            "naive_check_pass": audit.get("naive_check_pass"),
            "codes": sorted({r["code"] for r in audit.get("reasons", [])})})
    return out


def is_running(rid):
    p = PROCS.get(rid)
    return p is not None and p.poll() is None


def list_runs(show_all=False):
    if not RUNS.exists():
        return []
    rows = []
    for d in RUNS.iterdir():
        if not d.is_dir() or not NAME.match(d.name):
            continue
        if not show_all and not d.name.startswith(UI_PREFIXES):
            continue
        meta = _json(d / "run.json", {})
        if not meta and not (d / "ui.log").exists():
            continue
        ops = meta.get("ops", {})
        trials = [t for ts in ops.values() for t in ts]
        rows.append({"id": d.name, "modified": d.stat().st_mtime, "ops": sorted(ops) or _ops_from_log(d),
                     "mode": meta.get("mode"), "verified": sum(t.get("status") == "verified" for t in trials),
                     "trials": len(trials), "running": is_running(d.name)})
    return sorted(rows, key=lambda r: r["modified"], reverse=True)


def _ops_from_log(d):
    return sorted({p.parts[-4] for p in d.glob("*/t*/a*/audit.json")})


def run_detail(rid):
    d = run_dir(rid)
    meta = _json(d / "run.json", {})
    led = meta.get("ledger", [])
    trials = {op: {f"t{t['trial']}": {"status": t.get("status"), "hint": t.get("hint")} for t in ts}
              for op, ts in meta.get("ops", {}).items()}
    log = (d / "ui.log").read_text()[-6000:] if (d / "ui.log").exists() else ""
    decisions = [json.loads(x) for x in (d / "decisions.jsonl").read_text().splitlines()
                 if x.strip()] if (d / "decisions.jsonl").exists() else []
    return {"id": rid, "running": is_running(rid), "writable": rid.startswith(UI_PREFIXES), "mode": meta.get("mode"), "model": meta.get("model"),
            "sandbox": meta.get("sandbox"), "acceptance_seed": meta.get("acceptance_seed"),
            "hints": meta.get("hints", []),
            "agnes": {"calls": len(led), "tokens_in": sum(e.get("tokens_in", 0) for e in led),
                      "tokens_out": sum(e.get("tokens_out", 0) for e in led),
                      "retries": sum(len(e.get("retries", [])) for e in led),
                      "cost_usd_list_price": round(sum(e.get("cost_usd_list_price", 0) for e in led), 6)},
            "attempts": _attempts(d), "trials": trials, "decisions": decisions, "log": log,
            "exports": sorted(str(p.relative_to(d)) for p in (d / "export").glob("*/*.py")) if (d / "export").exists() else []}


def attempt_detail(rid, op, trial, attempt):
    a = attempt_dir(rid, op, trial, attempt)
    audit = _json(a / "audit.json", {})
    w = R.build(a)  # read-only: assembles the witness from files on disk
    src = (a / "candidate.py").read_text() if (a / "candidate.py").exists() else None
    return {"run": rid, "op": op, "trial": trial, "attempt": attempt, "witness": w,
            "pattern": {"dev": (audit.get("dev") or {}).get("pattern"),
                        "acceptance": (audit.get("acceptance") or {}).get("pattern"),
                        "targeted": (audit.get("acceptance") or {}).get("targeted")},
            "examples": ((audit.get("dev") or {}).get("examples") or [])[:4],
            "acceptance_examples_hidden": bool((audit.get("acceptance") or {}).get("examples")),
            "dynamic_tests": audit.get("dynamic_tests"), "benchmark_style_checks": audit.get("benchmark_style_checks"),
            "source": src, "audit_seconds": audit.get("seconds")}


def start_run(spec, trials=1, repairs=4, mode="record", recording=None, rid=None, hint="", first_trial=0):
    ops = {o["name"] for o in list_ops()}
    if spec not in ops:
        raise BenchError(f"unknown op {spec!r}")
    if mode not in ("live", "record", "replay"):
        raise BenchError("mode must be live, record or replay")
    trials, repairs = int(trials), int(repairs)
    if not (1 <= trials <= 5 and 0 <= repairs <= 8):
        raise BenchError("trials must be 1-5 and repairs 0-8")
    cmd = [PY, "-m", "kw.orchestrator", "--spec", spec, "--trials", str(trials), "--repairs", str(repairs),
           "--mode", mode, "--first-trial", str(int(first_trial))]
    if mode == "replay":
        if recording == "demo":
            # the recorded repair only matches if the held-out set (and so the feedback) is the one recorded
            cmd += ["--replay-from", str(DEMO_RECORDING), "--acceptance-seed", str(DEMO_SEED)]
        else:
            src = run_dir(recording) / "agnes"
            if not src.is_dir():
                raise BenchError("that run has no Agnes recording")
            cmd += ["--replay-from", str(src)]
    elif not status()["agnes_key"]:
        raise BenchError("No Agnes API key: put AGNES_API_KEY in .env, or replay a recording")
    if hint:
        cmd += ["--hint", hint]
    if rid:
        writable(rid)
    d = run_dir(rid) if rid else (RUNS / time.strftime("ui-%Y%m%d-%H%M%S"))
    if is_running(d.name):
        raise BenchError("this run is still going; wait for it to finish", 409)
    d.mkdir(parents=True, exist_ok=True)
    cmd += ["--run", str(d)]
    log = open(d / "ui.log", "a")
    log.write(f"\n$ {' '.join(cmd[1:])}\n")
    log.flush()
    PROCS[d.name] = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                     env={**os.environ, "PYTHONNOUSERSITE": "1"})
    return {"run": d.name, "command": cmd[1:]}


def _log_decision(d, attempt, decision, note, extra=None):
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "attempt": attempt, "decision": decision, "note": note,
           **(extra or {})}
    with open(d / "decisions.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def writable(rid):
    """Only runs started from the bench (or the demo) take decisions; evaluation runs are evidence, never edited."""
    if not rid.startswith(UI_PREFIXES):
        raise BenchError("evaluation runs are read-only: start a new run to approve, reject or revise", 403)


def decide(rid, op, trial, attempt, decision, note=""):
    writable(rid)
    a = attempt_dir(rid, op, trial, attempt)
    d = run_dir(rid)
    note = (note or "").strip()[:2000]
    label = f"{op}/{trial}/{attempt}"
    verdict = (_json(a / "audit.json", {}) or {}).get("verdict")
    if decision == "approve":
        if verdict != "PASS":
            raise BenchError(f"only a verified kernel can be approved (this one is {verdict})", 409)
        R.write(a)  # witness.json travels with the exported module
        out = d / "export" / f"{op}-{trial}-{attempt}"
        p = subprocess.run([PY, "-m", "kw.export", str(a), "--out", str(out)], cwd=ROOT, capture_output=True,
                           text=True, timeout=300, env={**os.environ, "PYTHONNOUSERSITE": "1"})
        if p.returncode != 0:
            raise BenchError(f"export failed: {(p.stderr or p.stdout)[-400:]}", 500)
        files = sorted(str(f.relative_to(d)) for f in out.iterdir())
        return {"decision": _log_decision(d, label, "approve", note, {"export": files}), "export": files}
    if decision == "reject":
        return {"decision": _log_decision(d, label, "reject", note)}
    if decision == "revise":
        if not note:
            raise BenchError("say what Agnes should change: the note goes into its prompt")
        meta = _json(d / "run.json", {})
        nxt = len(meta.get("ops", {}).get(op, []))
        started = start_run(op, 1, 4, "record", rid=rid, hint=note, first_trial=nxt)
        return {"decision": _log_decision(d, label, "revise", note, {"new_trial": f"t{nxt}"}), **started}
    raise BenchError("decision must be approve, reject or revise")


def export_file(rid, rel):
    d = run_dir(rid)
    f = (d / rel).resolve()
    if (d / "export").resolve() not in f.parents or not f.is_file():
        raise BenchError("unknown file", 404)
    return f


# ------------------------------------------------------------------ HTTP layer
def json_safe(o):
    """JSON has no inf/nan: an audit of a kernel that returned NaN records max_abs_err = inf. Send those as strings."""
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    return o


def make_app():
    from starlette.applications import Starlette
    from starlette.responses import FileResponse, JSONResponse
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    def api(fn):
        async def endpoint(request):
            try:
                if request.method == "POST" and request.headers.get("content-type", "").split(";")[0] != "application/json":
                    # a cross-site form or text/plain POST could start runs; JSON forces a CORS preflight we never answer
                    raise BenchError("expected Content-Type: application/json", 415)
                body = await request.json() if request.method == "POST" else {}
                if not isinstance(body, dict):
                    raise BenchError("expected a JSON object")
                return JSONResponse(json_safe(fn(request, body)))
            except BenchError as e:
                return JSONResponse({"error": str(e)}, status_code=e.status)
            except ValueError:
                return JSONResponse({"error": "malformed request"}, status_code=400)
        return endpoint

    p = lambda r, k: r.path_params[k]  # noqa: E731
    routes = [
        Route("/api/status", api(lambda r, b: status())),
        Route("/api/ops", api(lambda r, b: list_ops())),
        Route("/api/recordings", api(lambda r, b: recordings())),
        Route("/api/runs", api(lambda r, b: list_runs(r.query_params.get("all") == "1"))),
        Route("/api/runs", api(lambda r, b: start_run(b.get("op"), b.get("trials", 1), b.get("repairs", 4),
                                                      b.get("mode", "record"), b.get("recording"))), methods=["POST"]),
        Route("/api/runs/{rid}", api(lambda r, b: run_detail(p(r, "rid")))),
        Route("/api/runs/{rid}/{op}/{trial}/{attempt}",
              api(lambda r, b: attempt_detail(p(r, "rid"), p(r, "op"), p(r, "trial"), p(r, "attempt")))),
        Route("/api/runs/{rid}/{op}/{trial}/{attempt}/decision",
              api(lambda r, b: decide(p(r, "rid"), p(r, "op"), p(r, "trial"), p(r, "attempt"), b.get("decision"),
                                      b.get("note", ""))), methods=["POST"]),
    ]

    async def download(request):
        try:
            f = export_file(request.path_params["rid"], request.path_params["rel"])
        except BenchError as e:
            return JSONResponse({"error": str(e)}, status_code=e.status)
        return FileResponse(f, filename=f.name)

    routes.append(Route("/files/{rid}/{rel:path}", download))
    if DIST.exists():
        routes.append(Mount("/", StaticFiles(directory=DIST, html=True)))
    return Starlette(routes=routes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"WARNING: listening on {a.host}: anyone who can reach this port can run code on this GPU "
              "(there is no login).", file=sys.stderr)
    if not DIST.exists():
        print("note: no built frontend in kw/ui_dist (run `make ui-build`); only the API is served", file=sys.stderr)
    import uvicorn
    print(f"KernelWitness bench: http://{a.host}:{a.port}")
    uvicorn.run(make_app(), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
