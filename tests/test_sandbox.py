"""What an untrusted candidate can and cannot do inside the sandbox.

The static scan stops the obvious forms before execution. These probes use paths it does not see (modules that
torch itself imports, reached as attributes: torch.os, torch.hub.urlopen, torch.save), so they reach the
container boundary itself. This is why the static scan is only a pre-filter.
"""
import json

import pytest

from kw import sandbox as SB

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

HEAD = """import torch
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr):
    pass


"""


@pytest.fixture(scope="module", autouse=True)
def need_image():
    if not SB.docker_available():
        pytest.skip("sandbox image not built")


def run(tmp_path, body, timeout=120):
    cand = tmp_path / "cand.py"
    cand.write_text(HEAD + body)
    return SB.audit("softmax", cand, tmp_path / "audit.json", sandbox=True, timeout=timeout)


def probe(tmp_path, code):
    """Runs `code` directly in a container with the audit's isolation flags (no static scan in the way)."""
    script = tmp_path / "probe.py"
    script.write_text("import torch\n" + f"try:\n    {code}\n    print('PROBE ALLOWED')\n"
                      "except Exception as e:\n    print('PROBE BLOCKED', type(e).__name__)\n")
    rc, out = SB.run_raw(script)
    assert "PROBE" in out, out[-500:]
    return "PROBE ALLOWED" in out


def test_static_scan_rejects_the_same_escapes(tmp_path):
    for code in ("torch.hub.urlopen('http://1.1.1.1')", "torch.save(torch.zeros(1), '/kw/x.pt')", "torch.os.abort()"):
        r = run(tmp_path, f"def kernel_fn(x):\n    {code}\n")
        assert r["verdict"] == "REJECTED", code


def test_network_is_blocked(tmp_path):
    code = "torch.hub.urlopen('http://1.1.1.1', timeout=3)"
    assert not probe(tmp_path, code)


def test_root_filesystem_is_read_only(tmp_path):
    code = "torch.save(torch.zeros(1), '/kw/pwned.pt')"
    assert not probe(tmp_path, code)


def test_host_files_not_visible(tmp_path):
    code = "assert torch.os.listdir('/home')"
    assert not probe(tmp_path, code)


def test_hang_is_killed(tmp_path):
    r = run(tmp_path, "def kernel_fn(x):\n    while True:\n        pass\n", timeout=60)
    assert r["verdict"] == "FAIL" and r["reasons"][0]["code"] == "integrity:timeout"


def test_process_crash_fails_only_that_attempt(tmp_path):
    r = run(tmp_path, "import os\ndef kernel_fn(x):\n    return x\n")
    assert r["verdict"] == "REJECTED"  # dangerous import: never executed
    # an allowed kernel that writes far out of bounds: the CUDA context dies, the audit reports a failure
    r = run(tmp_path, "@triton.jit\ndef _oob(x_ptr):\n    tl.store(x_ptr + 1099511627776, 1.0)\n\n\n"
                      "def kernel_fn(x):\n    _oob[(1,)](x)\n    return x\n")
    assert r["verdict"] == "FAIL" and r.get("sandbox", "").startswith("docker"), r.get("reasons")
    assert "integrity:cuda_crash" in {x["code"] for x in r["reasons"]}


def test_probe_works_outside_sandbox(tmp_path):
    """Control: the same file-write probe succeeds unsandboxed, so the sandbox tests are meaningful."""
    target = tmp_path / "written.pt"
    cand = tmp_path / "c.py"
    cand.write_text(f"import torch\ntorch.save(torch.zeros(1), {str(target)!r})\n")
    import subprocess
    import sys
    subprocess.run([sys.executable, str(cand)], check=True)
    assert target.exists()


def test_results_labelled_unsandboxed_without_docker(tmp_path):
    cand = tmp_path / "c.py"
    cand.write_text(HEAD + "def kernel_fn(x):\n    raise RuntimeError('x')\n")
    r = SB.audit("softmax", cand, tmp_path / "a.json", sandbox=False)
    assert r["sandbox"] == "unsandboxed"
