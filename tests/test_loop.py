"""Loop behaviour with a scripted model and a stubbed audit (no GPU, no network):
repeated code and identical results trigger a fresh-conversation restart; PASS stops the trial; leakage-safe."""
import json

import pytest

from kw import llm as A
from kw import orchestrator as O
from kw import spec as S


def reply(code):
    return 200, {"choices": [{"message": {"content": f"```python\n{code}```"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 10}}


def fake_audit_factory(verdicts):
    def audit(spec_ref, cand, out_json, sandbox=True, python=None, **kw):
        v = verdicts.pop(0)
        res = {"verdict": v, "reasons": [] if v == "PASS" else [{"code": "correctness:dev", "msg": "1/2"}],
               "dev": {"passed": 1 if v != "PASS" else 2, "total": 2, "pattern": {}, "examples": [
                   {"dims": {"M": 7, "N": 13}, "dtype": "float32", "dist": "normal", "layout": "contiguous", "seed": 3,
                    "why": "wrong"}]}}
        out_json.write_text(json.dumps(res))
        return res
    return audit


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("KW_API_KEY", "k")
    monkeypatch.setenv("KW_BASE_URL", "http://llm.invalid/v1")
    monkeypatch.setenv("KW_MODEL", "test-model")
    monkeypatch.setattr(O.R, "write", lambda d: None)
    return tmp_path


def run(setup, monkeypatch, codes, verdicts, repairs=4):
    sent = []

    def transport(method, url, body, timeout):
        sent.append(body["messages"])
        return reply(codes.pop(0))
    client = A.LLMClient(rpm=0, transport=transport, sleep=lambda s: None)
    monkeypatch.setattr(O.SB, "audit", fake_audit_factory(verdicts))
    res = O.run_op(client, S.load_spec("softmax"), "softmax", setup, 0, repairs, "python", ("2.6", "3.2"),
                   log=lambda *a: None)
    return res, sent


def test_pass_stops_trial(setup, monkeypatch):
    res, sent = run(setup, monkeypatch, ["def kernel_fn(x): return 1\n", "def kernel_fn(x): return 2\n"], ["FAIL", "PASS"])
    assert res["status"] == "verified" and len(res["attempts"]) == 2
    assert len(sent[1]) == 4  # system, task, assistant, feedback: a normal repair


def test_identical_results_trigger_restart(setup, monkeypatch):
    codes = [f"def kernel_fn(x): return {i}\n" for i in range(5)]
    res, sent = run(setup, monkeypatch, codes, ["FAIL", "FAIL", "FAIL", "PASS"])
    # attempt 1 repeats attempt 0's result -> attempt 2 starts from a fresh 2-message conversation
    assert len(sent[2]) == 2 and "kept failing" in sent[2][-1]["content"]
    assert res["status"] == "verified"


def test_repeated_code_not_audited_and_restarts(setup, monkeypatch):
    same = "def kernel_fn(x): return 0\n"
    res, sent = run(setup, monkeypatch, [same, same, "def kernel_fn(x): return 9\n"], ["FAIL", "PASS"], repairs=2)
    assert res["attempts"][1]["codes"] == ["model:repeated_code"]
    assert len(sent[2]) == 2  # restarted
    assert res["status"] == "verified"


def test_budget_exhausted(setup, monkeypatch):
    codes = [f"def kernel_fn(x): return {i}\n" for i in range(3)]
    res, _ = run(setup, monkeypatch, codes, ["FAIL"] * 3, repairs=2)
    assert res["status"] == "budget_exhausted" and len(res["attempts"]) == 3


def test_minimal_feedback_sends_no_evidence(setup, monkeypatch):
    sent = []

    def transport(method, url, body, timeout):
        sent.append(body["messages"])
        return reply(f"def kernel_fn(x): return {len(sent)}\n")
    client = A.LLMClient(rpm=0, transport=transport, sleep=lambda s: None)
    monkeypatch.setattr(O.SB, "audit", fake_audit_factory(["FAIL", "PASS"]))
    O.run_op(client, S.load_spec("softmax"), "softmax", setup, 0, 2, "python", ("2.6", "3.2"), log=lambda *a: None,
             feedback="minimal")
    assert sent[1][-1]["content"] == O.MINIMAL_FEEDBACK
