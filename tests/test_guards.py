"""Runtime guards: new streams/graphs are blocked; PyTorch's own use of the current stream is not."""
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu

CODE = r'''
import torch
from kw.audit import guards as G
G.install()
s = torch.cuda.current_stream()
with torch.cuda.stream(s):
    pass
f = torch.compile(lambda x: torch.softmax(x, -1))
f(torch.randn(4, 8, device="cuda"))
assert not G.State.violations, G.State.violations
for make in (lambda: torch.cuda.Stream(), lambda: getattr(torch.cuda, "Str" + "eam")(priority=-1),
             lambda: torch.cuda.CUDAGraph()):
    try:
        make()
        raise SystemExit("not blocked")
    except G.GuardViolation:
        pass
print("OK", [v["code"] for v in G.State.violations])
'''


def test_guards_block_new_streams_but_not_current(cuda):
    p = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=600)
    assert p.stdout.startswith("OK"), p.stdout[-500:] + p.stderr[-2000:]
