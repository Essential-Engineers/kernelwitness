"""KernelWitness review UI (FR-61, FR-63, FR-16).

run: .venv/bin/streamlit run ui/app.py

1. Start a run: pick a built-in op or upload a spec file, choose trials/repairs and Agnes mode.
2. Watch it: attempt tree with per-stage verdicts, refreshed every few seconds.
3. Review: open the witness for a verified kernel, then approve / reject / revise (with a hint).
Every decision is appended to runs/<id>/decisions.jsonl with time and reason.
"""
import json
import pathlib
import subprocess
import sys
import time

import streamlit as st
import streamlit.components.v1 as components

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kw import spec as S  # noqa: E402

RUNS = ROOT / "runs"
PY = str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv" / "bin" / "python").exists() else sys.executable

st.set_page_config(page_title="KernelWitness", layout="wide")


def list_runs():
    if not RUNS.exists():
        return []
    return sorted((p for p in RUNS.iterdir() if (p / "run.json").exists() or (p / "ui.log").exists()),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def start_run(spec_ref, trials, repairs, mode, replay_from=None, run_dir=None, hint="", first_trial=0, no_docker=False):
    run_dir = run_dir or RUNS / time.strftime("ui-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "kw.orchestrator", "--spec", spec_ref, "--trials", str(trials), "--repairs", str(repairs),
           "--mode", mode, "--run", str(run_dir), "--first-trial", str(first_trial)]
    if mode == "replay":
        cmd += ["--replay-from", str(replay_from)]
    if hint:
        cmd += ["--hint", hint]
    if no_docker:
        cmd += ["--no-docker"]
    log = open(run_dir / "ui.log", "a")
    subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return run_dir


def decide(run_dir, attempt_dir, decision, reason):
    with open(run_dir / "decisions.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "attempt": str(attempt_dir),
                            "decision": decision, "reason": reason}) + "\n")


def attempts(run_dir):
    out = []
    for audit in sorted(run_dir.glob("*/t*/a*/audit.json")):
        try:
            a = json.loads(audit.read_text())
        except ValueError:
            continue
        out.append((audit.parent, a))
    return out


# ------------------------------------------------------------------ sidebar: new run
with st.sidebar:
    st.header("New task")
    specs = S.builtin_specs()
    src = st.radio("Op", ["Built-in", "Upload spec file"], horizontal=True)
    spec_ref, spec_err = None, None
    if src == "Built-in":
        spec_ref = st.selectbox("Built-in op", sorted(specs))
    else:
        up = st.file_uploader("Spec (.py with one OpSpec subclass)", type=["py"])
        if up is not None:
            dest = RUNS / "uploaded_specs" / up.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(up.getvalue())
            try:
                S.validate_spec(S.load_spec(str(dest)))
                spec_ref = str(dest)
            except Exception as e:  # FR-63: show the error, never a traceback page
                spec_err = f"{type(e).__name__}: {e}"
    if spec_err:
        st.error(f"Invalid spec: {spec_err}")
    trials = st.number_input("Trials", 1, 5, 1)
    repairs = st.number_input("Repair rounds", 0, 8, 4)
    mode = st.selectbox("Agnes mode", ["record", "live", "replay"],
                        help="record = live calls, saved for offline replay; replay = no network")
    replay_from = None
    if mode == "replay":
        recs = [p / "agnes" for p in list_runs() if (p / "agnes").exists()]
        if recs:
            replay_from = st.selectbox("Recording", recs, format_func=lambda p: p.parent.name)
        else:
            st.warning("No recordings yet. Run once in record mode first.")
    no_docker = st.checkbox("Run unsandboxed (dev only)", value=False)
    can_start = spec_ref is not None and (mode != "replay" or replay_from is not None)
    if st.button("Start run", type="primary", disabled=not can_start):
        rd = start_run(spec_ref, trials, repairs, mode, replay_from, no_docker=no_docker)
        st.session_state["run"] = str(rd)
        st.success(f"Started {rd.name}")

# ------------------------------------------------------------------ main: runs and review
st.title("KernelWitness")
st.caption("AI writes the kernel. KernelWitness decides whether to trust it.")
runs = list_runs()
if not runs:
    st.info("No runs yet. Start one from the sidebar.")
    st.stop()
names = [r.name for r in runs]
default = names.index(pathlib.Path(st.session_state["run"]).name) if st.session_state.get("run") in map(str, runs) else 0
run_dir = runs[st.selectbox("Run", range(len(runs)), index=default, format_func=lambda i: names[i])]


@st.fragment(run_every="5s")
def live_view():
    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    if meta:
        led = meta.get("ledger", [])
        c = st.columns(5)
        c[0].metric("Model", meta.get("model", "?"))
        c[1].metric("Agnes calls", len(led))
        c[2].metric("Tokens in/out", f"{sum(e['tokens_in'] for e in led)}/{sum(e['tokens_out'] for e in led)}")
        c[3].metric("Retries", sum(len(e.get("retries", [])) for e in led))
        c[4].metric("Sandbox", meta.get("sandbox", "?"))
    rows = []
    for d, a in attempts(run_dir):
        dev, acc = a.get("dev") or {}, a.get("acceptance") or {}
        rows.append({"op": d.parts[-3], "trial": d.parts[-2], "attempt": d.parts[-1], "verdict": a.get("verdict"),
                     "dev": f"{dev.get('passed')}/{dev.get('total')}" if dev else "",
                     "held-out": f"{acc.get('passed')}/{acc.get('total')}" if acc else "",
                     "naive check": {True: "pass", False: "fail"}.get(a.get("naive_check_pass"), ""),
                     "reasons": ", ".join(sorted({r["code"] for r in a.get("reasons", [])}))})
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    log = run_dir / "ui.log"
    if log.exists():
        with st.expander("Run log"):
            st.code(log.read_text()[-4000:] or "(empty)")


live_view()

st.subheader("Review")
atts = attempts(run_dir)
if not atts:
    st.stop()
labels = [f"{d.parts[-3]} / {d.parts[-2]} / {d.parts[-1]}: {a.get('verdict')}" for d, a in atts]
pick = st.selectbox("Attempt", range(len(atts)), index=len(atts) - 1, format_func=lambda i: labels[i])
adir, audit = atts[pick]
left, right = st.columns([3, 2])
with left:
    wh = adir / "witness.html"
    if wh.exists():
        components.html(wh.read_text(), height=900, scrolling=True)
    else:
        st.write("No witness (the candidate did not pass). Audit reasons:")
        for r in audit.get("reasons", []):
            st.markdown(f"- `{r['code']}`: {r['msg']}")
        if (adir / "candidate.py").exists():
            st.code((adir / "candidate.py").read_text(), language="python")
with right:
    st.markdown("**Decision**")
    reason = st.text_area("Reason or hint for Agnes", key=f"reason-{adir}")
    b1, b2, b3 = st.columns(3)
    if b1.button("Approve", disabled=audit.get("verdict") != "PASS", help="Only verified kernels can be approved"):
        decide(run_dir, adir, "approve", reason)
        st.success("Approved. Export the module with: python -m kw.export " + str(adir))
    if b2.button("Reject"):
        decide(run_dir, adir, "reject", reason)
        st.warning("Rejected and logged.")
    if b3.button("Revise", disabled=not reason.strip(), help="Starts a new trial with your hint in the prompt"):
        decide(run_dir, adir, "revise", reason)
        meta = json.loads((run_dir / "run.json").read_text())
        op = adir.parts[-3]
        next_trial = len(meta.get("ops", {}).get(op, []))
        start_run(op, 1, 4, "record", run_dir=run_dir, hint=reason, first_trial=next_trial)
        st.info(f"Started trial t{next_trial} with your hint.")
    dec = run_dir / "decisions.jsonl"
    if dec.exists():
        st.markdown("**Decision log**")
        for line in dec.read_text().splitlines()[-8:]:
            d = json.loads(line)
            st.caption(f"{d['time']} {d['decision']}: {pathlib.Path(d['attempt']).relative_to(run_dir)} {d['reason']}")
