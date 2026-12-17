"""T-UI-1 / T-UI-4: the bench API lists runs with and without data, and renders a run and an attempt without errors."""
import json

from kw import server as SV


def test_empty_bench(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "RUNS", tmp_path / "missing")
    assert SV.list_runs() == [] and SV.list_runs(True) == []


def test_bench_renders_a_run(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "RUNS", tmp_path)
    rd = tmp_path / "ui-test"
    a = rd / "softmax" / "t0" / "a0"
    a.mkdir(parents=True)
    (rd / "run.json").write_text(json.dumps({"model": "test-model", "sandbox": "docker", "mode": "replay",
                                             "ops": {"softmax": [{"trial": 0, "status": "budget_exhausted"}]},
                                             "ledger": [{"tag": "softmax/t0/a0", "tokens_in": 1, "tokens_out": 2,
                                                         "cost_usd_list_price": 0, "retries": []}]}))
    (a / "audit.json").write_text(json.dumps({"spec": "softmax", "verdict": "FAIL", "dev": {"passed": 1, "total": 2},
                                              "reasons": [{"code": "correctness:dev", "msg": "1/2"}]}))
    (a / "candidate.py").write_text("def kernel_fn(x):\n    return x\n")
    runs = SV.list_runs()
    assert [r["id"] for r in runs] == ["ui-test"] and runs[0]["trials"] == 1
    d = SV.run_detail("ui-test")
    assert d["attempts"]["softmax"]["t0"][0]["codes"] == ["correctness:dev"]
    assert d["model_calls"]["calls"] == 1
    att = SV.attempt_detail("ui-test", "softmax", "t0", "a0")
    assert att["witness"]["verdict"] == "FAIL" and att["source"].startswith("def kernel_fn")
    assert any(r["code"] == "correctness:dev" for r in att["witness"]["reasons"])
