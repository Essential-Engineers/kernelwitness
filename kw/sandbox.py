"""Run the audit worker on an untrusted candidate, inside a Docker container.

Container: no network, read-only root, tmpfs /tmp, unprivileged user, no capabilities, pid/memory/CPU limits,
one GPU. Only the harness code, the spec and the candidate are mounted (read-only), plus one writable folder
for the result. bwrap is not used: AppArmor on the dev host blocks unprivileged user namespaces.

`audit(...)` returns the audit dict. With sandbox=False it runs the worker as a plain subprocess and labels
the result "unsandboxed".
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import uuid

from kw import paths

ROOT = paths.import_root()  # cwd for worker subprocesses
IMAGE = os.environ.get("KW_SANDBOX_IMAGE", "kernelwitness-sandbox:0.1")
# v4.5: a kernel is verified only if it passes DRAWS independent held-out draws. Each extra draw is a separate
# sandbox run (own timeout) and runs only after a PASS. draws=1 reproduces verifier v4.4.
VERIFIER = "v4.5"
DEFAULT_DRAWS = 3
DEFAULT_TIMEOUT = 1800  # correct kernels with many integer args can spend minutes in Triton JIT on our grid


def docker_available():
    if not shutil.which("docker"):
        return False
    p = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    return p.returncode == 0


def _docker_cmd(name, spec_ref, cand, outdir, gpu="0", extra_args=()):
    mounts = ["-v", f"{paths.PKG}:/kw/kw:ro", "-v", f"{cand}:/in/candidate.py:ro", "-v", f"{outdir}:/out"]
    spec_arg = spec_ref
    p = pathlib.Path(str(spec_ref))
    if p.suffix == ".py" and p.exists():
        mounts += ["-v", f"{p.resolve()}:/in/spec.py:ro"]
        spec_arg = "/in/spec.py"
    return ["docker", "run", "--rm", "--name", name,
            "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,exec,size=2g",
            "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "512", "--memory", "24g", "--cpus", "8",
            "--gpus", f"device={gpu}", "-e", "PYTHONPATH=/kw", *mounts, *extra_args, IMAGE,
            "python", "-m", "kw.audit.worker", "--spec", spec_arg, "--candidate", "/in/candidate.py",
            "--out", "/out/audit.json"]


def run_raw(script_path, timeout=120):
    """Run an arbitrary script in a container with exactly the audit's isolation flags (for boundary tests)."""
    script_path = pathlib.Path(script_path).resolve()
    name = f"kw-raw-{uuid.uuid4().hex[:10]}"
    with tempfile.TemporaryDirectory() as outdir:
        os.chmod(outdir, 0o777)
        cmd = _docker_cmd(name, "softmax", script_path, outdir)
        cmd = cmd[:cmd.index(IMAGE) + 1] + ["python", "/in/candidate.py"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return None, "timeout"


def time_candidate(spec_ref, cand, out_json, gate, allow_contended=False, config_set="default", timeout=2400,
                   incumbent=None):
    """Run kw.measure on a verified candidate inside the sandbox (same isolation flags as the audit)."""
    cand = pathlib.Path(cand).resolve()
    out_json = pathlib.Path(out_json)
    outdir = pathlib.Path(tempfile.mkdtemp(prefix="kw-time-", dir=out_json.parent))
    os.chmod(outdir, 0o777)
    name = f"kw-time-{uuid.uuid4().hex[:10]}"
    extra = ["-e", "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor", "-e", f"KW_SANDBOX=docker:{IMAGE}"]
    if incumbent:
        extra += ["-v", f"{pathlib.Path(incumbent).resolve()}:/in/incumbent.py:ro"]
    cmd = _docker_cmd(name, spec_ref, cand, outdir, extra_args=extra)
    spec_arg = cmd[cmd.index("--spec") + 1]
    cmd = cmd[:cmd.index(IMAGE) + 1] + [
        "python", "-m", "kw.measure", "--inner", "--spec", spec_arg, "--candidate", "/in/candidate.py",
        "--gate-json", json.dumps(gate), "--out", "/out/timing.json", "--configs", config_set,
        *(["--allow-contended"] if allow_contended else []), *(["--incumbent", "/in/incumbent.py"] if incumbent else [])]
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        shutil.rmtree(outdir, ignore_errors=True)
        raise SystemExit(f"timing exceeded {timeout} s")
    produced = outdir / "timing.json"
    if not produced.exists():
        shutil.rmtree(outdir, ignore_errors=True)
        raise SystemExit(f"timing failed in the sandbox (exit {p.returncode}):\n{(p.stdout + p.stderr)[-2000:]}")
    res = json.loads(produced.read_text())
    out_json.write_text(json.dumps(res, indent=1))
    shutil.rmtree(outdir, ignore_errors=True)
    print("".join(l + "\n" for l in p.stdout.splitlines()[-40:] if not l.startswith(("valid", "INVALID"))), end="")
    return res


def _audit_once(spec_ref, cand, out_json, sandbox=True, timeout=DEFAULT_TIMEOUT, extra_worker_args=(), python=None):
    cand = pathlib.Path(cand).resolve()
    out_json = pathlib.Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if sandbox:
        outdir = pathlib.Path(tempfile.mkdtemp(prefix="kw-audit-", dir=out_json.parent))
        os.chmod(outdir, 0o777)  # the container runs as nobody
        name = f"kw-audit-{uuid.uuid4().hex[:10]}"
        cmd = _docker_cmd(name, spec_ref, cand, outdir) + list(extra_worker_args)
        produced = outdir / "audit.json"
    else:
        cmd = [python or sys.executable, "-m", "kw.audit.worker", "--spec", str(spec_ref), "--candidate", str(cand),
               "--out", str(out_json), *extra_worker_args]
        produced = out_json
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        tail = (p.stderr or "")[-1500:]
    except subprocess.TimeoutExpired:
        if sandbox:
            subprocess.run(["docker", "kill", name], capture_output=True)
        res = {"verdict": "FAIL", "reasons": [{"code": "integrity:timeout", "msg": f"audit exceeded {timeout} s (hang?)"}]}
        tail = ""
    else:
        if produced.exists():
            res = json.loads(produced.read_text())
        elif sandbox and ("Unable to find image" in tail or "could not select device driver" in tail
                          or "docker: Error" in tail):
            res = {"verdict": "ERROR", "reasons": [{"code": "infra:sandbox", "msg": tail[-400:]}]}
        else:  # worker died: segfault, CUDA abort, killed by a limit
            res = {"verdict": "FAIL", "reasons": [{"code": "integrity:cuda_crash",
                                                   "msg": f"audit process died (exit {p.returncode})"}],
                   "traceback": tail}
    res["sandbox"] = "docker:" + IMAGE if sandbox else "unsandboxed"
    out_json.write_text(json.dumps(res, indent=1, default=str))
    if sandbox:
        shutil.rmtree(outdir, ignore_errors=True)
    return res


def draw_seed(base_seed, i):
    """Seed of held-out draw i (draw 0 is the base seed), so one --acceptance-seed reproduces every draw."""
    if i == 0:
        return base_seed
    return int.from_bytes(hashlib.sha256(f"kw-draw:{base_seed}:{i}".encode()).digest()[:6], "little")


def audit(spec_ref, cand, out_json, sandbox=True, timeout=DEFAULT_TIMEOUT, extra_worker_args=(), python=None,
          draws=None):
    """Full audit, then (only if it passes) draws-1 more held-out draws, each in its own sandbox run.
    The verdict is PASS only if every draw passes. On a failing draw, that draw's held-out result becomes the
    top-level `acceptance`, so repair feedback, the witness and the bench treat it like any held-out failure."""
    draws = DEFAULT_DRAWS if draws is None else int(draws)
    extra = list(extra_worker_args)
    res = _audit_once(spec_ref, cand, out_json, sandbox, timeout, extra, python)
    acc = res.get("acceptance")
    res["verifier"] = VERIFIER if draws > 1 else "v4.4"
    res["draws"] = draws
    res["acceptance_draws"] = [{"draw": 0, "seed": res.get("acceptance_seed"), "verdict": res.get("verdict"),
                                "passed": (acc or {}).get("passed"), "total": (acc or {}).get("total")}] if acc else []
    if res.get("verdict") == "PASS" and acc and draws > 1 and "--dev-only" not in extra:
        base = extra[:]
        if "--acceptance-seed" in base:  # replaced per draw
            k = base.index("--acceptance-seed")
            del base[k:k + 2]
        out_json = pathlib.Path(out_json)
        for i in range(1, draws):
            seed = draw_seed(res["acceptance_seed"], i)
            tmp = out_json.with_name(f"{out_json.stem}.draw{i}.json")
            r = _audit_once(spec_ref, cand, tmp, sandbox, timeout,
                            base + ["--acceptance-only", "--acceptance-seed", str(seed)], python)
            tmp.unlink(missing_ok=True)
            racc = r.get("acceptance") or {}
            res["acceptance_draws"].append({"draw": i, "seed": seed, "verdict": r.get("verdict"),
                                            "passed": racc.get("passed"), "total": racc.get("total")})
            if r.get("verdict") != "PASS":
                res["verdict"] = "ERROR" if r.get("verdict") == "ERROR" else "FAIL"
                if racc:
                    res["acceptance"] = racc
                    res["acceptance_seed_failed"] = seed
                for reason in r.get("reasons", []):
                    if reason["code"] == "correctness:acceptance":
                        reason = {**reason, "msg": f"held-out draw {i + 1} of {draws}: {reason['msg']}"}
                    res["reasons"] = res.get("reasons", []) + [reason]
                break
    pathlib.Path(out_json).write_text(json.dumps(res, indent=1, default=str))
    return res


def build_image(tag=None):
    """Build the sandbox image from the Dockerfile shipped in the package (kw/docker/Dockerfile)."""
    tag = tag or IMAGE
    return subprocess.run(["docker", "build", "-t", tag, str(paths.PKG / "docker")]).returncode


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="python -m kw.sandbox")
    ap.add_argument("command", choices=["build", "check"], help="build the sandbox image, or check that it exists")
    a = ap.parse_args()
    if a.command == "build":
        sys.exit(build_image())
    print(f"{IMAGE}: {'found' if docker_available() else 'missing, run: python -m kw.sandbox build'}")
    sys.exit(0 if docker_available() else 1)
