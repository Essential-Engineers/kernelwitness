"""One-command reproducible test case (NFR-2): `make demo` or `python -m kw.demo`.

Replays a RECORDED Agnes session (no network, no API key) for SwiGLU from E-GEN run 2, through the real audit in
the Docker sandbox, and writes the witness. The story it shows:
  attempt 0: Agnes's kernel passes all 252 development cases and the naive one-shape check,
             but fails fresh held-out acceptance cases -> rejected, with dev-only feedback
  attempt 1: Agnes's repair passes development, held-out acceptance and every integrity check -> verified
The Agnes replies are recorded; the audit itself runs live on your GPU, so the verdicts are recomputed.
The held-out seed is FIXED (DEMO_SEED) so the replay is deterministic: normally every audit draws fresh held-out
seeds and shapes. With this seed the held-out set includes a 65966-row case, which attempt 0 cannot launch
(its grid puts rows on a grid axis limited to 65535).
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEMO_SEED = 21


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-docker", action="store_true", help="dev only: audit unsandboxed")
    a = ap.parse_args()
    run = ROOT / "runs" / time.strftime("demo-%Y%m%d-%H%M%S")
    print("KernelWitness demo: REPLAY of a recorded Agnes session (agnes-3.0-flash, E-GEN run 2, SwiGLU trial 0).")
    print("Agnes replies come from demo/recording/; the audit runs live on this GPU, with a fixed held-out seed "
          f"({DEMO_SEED}) so the replay is deterministic.\n")
    t0 = time.time()
    cmd = [sys.executable, "-m", "kw.orchestrator", "--spec", "swiglu", "--trials", "1", "--repairs", "4",
           "--mode", "replay", "--replay-from", str(ROOT / "demo" / "recording"), "--run", str(run),
           "--acceptance-seed", str(DEMO_SEED)]
    if a.no_docker:
        cmd.append("--no-docker")
    p = subprocess.run(cmd, cwd=ROOT)
    if p.returncode != 0:
        sys.exit(p.returncode)
    res = json.loads((run / "run.json").read_text())["ops"]["swiglu"][0]
    print(f"\nresult: {res['status']} after {len(res['attempts'])} attempt(s) in {time.time() - t0:.0f} s")
    for at in res["attempts"]:
        print(f"  attempt {at['attempt']}: {at['verdict']}  dev {at['dev']}  held-out {at['acceptance']}  "
              f"naive check {'PASS' if at['naive_check_pass'] else 'FAIL'}  {', '.join(at['codes']) or ''}")
    if res["status"] == "verified":
        adir = pathlib.Path(res["accepted"]).parent
        print(f"\nwitness: {adir / 'witness.html'}")
        print(f"replay a failing case or re-audit: python -m kw.audit.worker --spec swiglu --candidate {adir / 'candidate.py'} --out /tmp/a.json")
    sys.exit(0 if res["status"] == "verified" else 1)


if __name__ == "__main__":
    main()
