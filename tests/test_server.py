"""Review-bench server logic (no GPU, no HTTP, no subprocess runs)."""
import json

import pytest

from kw import server as SV


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "RUNS", tmp_path)
    for k, verdict in (("a0", "FAIL"), ("a1", "PASS")):
        d = tmp_path / "ui-x" / "swiglu" / "t0" / k
        d.mkdir(parents=True)
        (d / "audit.json").write_text(json.dumps({"spec": "swiglu", "verdict": verdict, "reasons": []}))
        (d / "candidate.py").write_text("def kernel_fn(x):\n    return x\n")
    (tmp_path / "secret.txt").write_text("x")
    return tmp_path


@pytest.mark.parametrize("args", [("..", "swiglu", "t0", "a0"), ("ui-x", "..", "t0", "a0"), ("ui-x", "swiglu", "t0/../..", "a0"),
                                  ("ui-x", "swiglu", "t0", "a0/../../.."), ("/etc", "swiglu", "t0", "a0"), ("ui-x", "swiglu", "t9", "a0")])
def test_paths_outside_runs_are_refused(runs, args):
    with pytest.raises(SV.BenchError) as e:
        SV.attempt_dir(*args)
    assert e.value.status == 404


def test_export_download_stays_inside_export_folder(runs):
    with pytest.raises(SV.BenchError):
        SV.export_file("ui-x", "../secret.txt")
    with pytest.raises(SV.BenchError):
        SV.export_file("ui-x", "swiglu/t0/a1/candidate.py")


def test_approve_requires_a_verified_kernel(runs):
    with pytest.raises(SV.BenchError) as e:
        SV.decide("ui-x", "swiglu", "t0", "a0", "approve")
    assert e.value.status == 409
    assert not (runs / "ui-x" / "decisions.jsonl").exists()


def test_each_decision_logs_one_line(runs):
    SV.decide("ui-x", "swiglu", "t0", "a0", "reject", "wrong on large M")
    SV.decide("ui-x", "swiglu", "t0", "a1", "reject", "")
    lines = (runs / "ui-x" / "decisions.jsonl").read_text().splitlines()
    assert [json.loads(x)["attempt"] for x in lines] == ["swiglu/t0/a0", "swiglu/t0/a1"]
    assert json.loads(lines[0])["note"] == "wrong on large M"


def test_revise_needs_a_note_and_unknown_decisions_fail(runs):
    with pytest.raises(SV.BenchError):
        SV.decide("ui-x", "swiglu", "t0", "a0", "revise", "  ")
    with pytest.raises(SV.BenchError):
        SV.decide("ui-x", "swiglu", "t0", "a0", "ship-it")


def test_replay_uses_the_run_recording(runs, monkeypatch):
    seen = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd

        def poll(self):
            return 0
    monkeypatch.setattr(SV.subprocess, "Popen", FakePopen)
    (runs / "ui-x" / "agnes").mkdir()  # runs made before the rename keep their old folder name
    (runs / "ui-y" / "recording").mkdir(parents=True)
    assert {r["id"] for r in SV.recordings()} == {"ui-x", "ui-y"}
    SV.start_run("swiglu", mode="replay", recording="ui-x")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--replay-from") + 1] == str(runs / "ui-x" / "agnes")
    assert "--acceptance-seed" not in cmd and "--no-docker" not in cmd


def test_start_run_validates_input(runs):
    (runs / "ui-x" / "recording").mkdir()
    with pytest.raises(SV.BenchError):
        SV.start_run("not_an_op", mode="replay", recording="ui-x")
    with pytest.raises(SV.BenchError):
        SV.start_run("swiglu", trials=50, mode="replay", recording="ui-x")
    with pytest.raises(SV.BenchError):  # a run without a recording
        SV.start_run("swiglu", mode="replay", recording="secret.txt")


def test_live_run_needs_a_configured_model(runs, monkeypatch):
    monkeypatch.setenv("KW_HOME", str(runs))  # no .env here
    for k in ("KW_API_KEY", "KW_BASE_URL", "KW_MODEL", "AGNES_API_KEY", "AGNES_BASE_URL", "AGNES_MODEL"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SV.BenchError) as e:
        SV.start_run("swiglu", mode="record")
    assert "KW_API_KEY" in str(e.value)


def test_op_list_reads_specs_without_torch():
    names = {o["name"] for o in SV.list_ops()}
    assert {"swiglu", "softmax", "rope"} <= names and len(names) == 15


def test_evaluation_runs_are_read_only(runs):
    d = runs / "egen-9" / "swiglu" / "t0" / "a1"
    d.mkdir(parents=True)
    (d / "audit.json").write_text(json.dumps({"spec": "swiglu", "verdict": "PASS", "reasons": []}))
    (runs / "egen-9" / "run.json").write_text('{"ops": {}}')
    for decision in ("approve", "reject", "revise"):
        with pytest.raises(SV.BenchError) as e:
            SV.decide("egen-9", "swiglu", "t0", "a1", decision, "note")
        assert e.value.status == 403
    assert (runs / "egen-9" / "run.json").read_text() == '{"ops": {}}'
    assert not (runs / "egen-9" / "decisions.jsonl").exists() and not (runs / "egen-9" / "export").exists()


def test_non_finite_numbers_are_sent_as_strings():
    d = {"a": [1.0, float("inf"), {"b": float("nan")}], "c": -float("inf"), "d": "x"}
    out = SV.json_safe(d)
    assert out == {"a": [1.0, "inf", {"b": "nan"}], "c": "-inf", "d": "x"}
    json.dumps(out, allow_nan=False)
