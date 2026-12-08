"""Run the audit worker on an untrusted candidate, inside a Docker container (FR-70..73).

Container: no network, read-only root, tmpfs /tmp, unprivileged user, no capabilities, pid/memory/CPU limits,
one GPU. Only the harness code, the spec and the candidate are mounted (read-only), plus one writable folder
for the result. bwrap is not used: AppArmor on the dev host blocks unprivileged user namespaces.

`audit(...)` returns the audit dict. With sandbox=False it runs the worker as a plain subprocess and labels
the result "unsandboxed".
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("KW_SANDBOX_IMAGE", "kernelwitness-sandbox:0.1")
DEFAULT_TIMEOUT = 1800  # correct kernels with many integer args can spend minutes in Triton JIT on our grid


def docker_available():
    if not shutil.which("docker"):
        return False
    p = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    return p.returncode == 0


def _docker_cmd(name, spec_ref, cand, outdir, gpu="0", extra_args=()):
    mounts = ["-v", f"{ROOT / 'kw'}:/kw/kw:ro", "-v", f"{cand}:/in/candidate.py:ro", "-v", f"{outdir}:/out"]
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


def audit(spec_ref, cand, out_json, sandbox=True, timeout=DEFAULT_TIMEOUT, extra_worker_args=(), python=None):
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
