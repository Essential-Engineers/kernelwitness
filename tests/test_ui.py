"""T-UI-1 / T-UI-4: the app loads with and without runs, and shows a run's attempts without exceptions."""
import json
import pathlib
import shutil

import pytest
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = str(ROOT / "ui" / "app.py")


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    runs = ROOT / "runs"
    rd = runs / "zz-uitest"
    shutil.rmtree(rd, ignore_errors=True)
    a = rd / "softmax" / "t0" / "a0"
    a.mkdir(parents=True)
    (rd / "run.json").write_text(json.dumps({"model": "agnes-3.0-flash", "sandbox": "docker", "ops": {"softmax": [{}]},
                                             "ledger": [{"tag": "softmax/t0/a0", "tokens_in": 1, "tokens_out": 2,
                                                         "cost_usd_list_price": 0, "retries": []}]}))
    (a / "audit.json").write_text(json.dumps({"verdict": "FAIL", "dev": {"passed": 1, "total": 2},
                                              "reasons": [{"code": "correctness:dev", "msg": "1/2"}]}))
    (a / "candidate.py").write_text("def kernel_fn(x):\n    return x\n")
    yield rd
    shutil.rmtree(rd, ignore_errors=True)


def test_app_renders_a_run(fake_run):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("correctness:dev" in m.value for m in at.markdown)
