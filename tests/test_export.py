"""T-EXP-1: an exported op passes torch.library.opcheck and matches eager under torch.compile(fullgraph=True)."""
import importlib.util
import json
import shutil
import subprocess
import sys

import pytest
import torch

from kw import export as E
from kw import spec as S

pytestmark = pytest.mark.gpu
ROOT = E.pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("op", ["softmax", "cross_entropy"])
def test_export_opcheck_and_compile(cuda, tmp_path, op):
    att = tmp_path / "run" / op / "t0" / "a0"
    att.mkdir(parents=True)
    shutil.copy(ROOT / "corpus" / op / "good_reference.py", att / "candidate.py")
    (att / "audit.json").write_text(json.dumps({"verdict": "PASS", "spec": op}))
    path = E.export(att, tmp_path / "kw_ops")
    # import in a fresh process: only the module, torch and triton are needed
    code = (f"import sys; sys.path.insert(0, {str(path.parent)!r}); import {op}, torch; "
            f"print(hasattr(torch.ops.kw, {op!r}))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "True"
    s = importlib.util.spec_from_file_location(f"exp_{op}", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    spec = S.load_spec(op)
    inputs = S.make_inputs(spec, S.shape_dims(spec, (64, 1000)), torch.float16, "normal", "contiguous", 1)
    fn = getattr(torch.ops.kw, op)
    torch.library.opcheck(fn, inputs, test_utils=("test_schema", "test_faketensor"))
    eager = fn(*inputs)
    compiled = torch.compile(lambda *a: fn(*a), fullgraph=True)(*inputs)
    assert torch.equal(eager, compiled)


def test_refuses_unverified(tmp_path):
    att = tmp_path / "a0"
    att.mkdir()
    (att / "audit.json").write_text(json.dumps({"verdict": "FAIL", "spec": "softmax"}))
    with pytest.raises(SystemExit):
        E.export(att, tmp_path / "out")
