"""Verifier v4.5: a kernel must pass several independent held-out draws (no GPU: the sandbox run is faked)."""
import json

import pytest

from kw import sandbox as SB


def fake_runs(monkeypatch, verdicts):
    """verdicts[i] is the verdict of sandbox run i (run 0 is the full audit, later runs are extra draws)."""
    calls = []

    def once(spec, cand, out, sandbox, timeout, extra, python):
        i = len(calls)
        calls.append(list(extra))
        v = verdicts[i]
        acc = {"passed": 10 if v == "PASS" else 7, "total": 10, "pattern": {"shape": {"draw": i}}}
        res = {"verdict": v, "acceptance": acc, "acceptance_seed": 1234 if i == 0 else None,
               "reasons": [] if v == "PASS" else [{"code": "correctness:acceptance", "msg": "7/10 held-out cases pass"}]}
        if i == 0:
            res["dev"] = {"passed": 5, "total": 5}
        pathlib_out = out
        pathlib_out.write_text(json.dumps(res))
        return res
    monkeypatch.setattr(SB, "_audit_once", once)
    return calls


def test_all_draws_pass(monkeypatch, tmp_path):
    calls = fake_runs(monkeypatch, ["PASS", "PASS", "PASS"])
    r = SB.audit("softmax", tmp_path / "k.py", tmp_path / "audit.json", draws=3)
    assert r["verdict"] == "PASS" and len(calls) == 3 and r["verifier"] == "v4.5"
    assert [d["draw"] for d in r["acceptance_draws"]] == [0, 1, 2]
    assert all("--acceptance-only" in c for c in calls[1:])
    assert json.loads((tmp_path / "audit.json").read_text())["draws"] == 3


def test_a_failing_draw_fails_the_audit_and_becomes_the_feedback(monkeypatch, tmp_path):
    calls = fake_runs(monkeypatch, ["PASS", "FAIL", "PASS"])
    r = SB.audit("softmax", tmp_path / "k.py", tmp_path / "audit.json", draws=3)
    assert r["verdict"] == "FAIL" and len(calls) == 2  # stops at the first failing draw
    assert r["acceptance"]["pattern"] == {"shape": {"draw": 1}}  # the failing draw is what repair feedback sees
    assert r["reasons"][0]["code"] == "correctness:acceptance" and "draw 2 of 3" in r["reasons"][0]["msg"]
    assert r["acceptance_seed"] == 1234 and r["acceptance_seed_failed"] == SB.draw_seed(1234, 1)


def test_no_extra_draws_after_a_failure_or_with_one_draw(monkeypatch, tmp_path):
    calls = fake_runs(monkeypatch, ["FAIL"])
    assert SB.audit("softmax", tmp_path / "k.py", tmp_path / "a.json", draws=3)["verdict"] == "FAIL"
    assert len(calls) == 1
    calls = fake_runs(monkeypatch, ["PASS"])
    r = SB.audit("softmax", tmp_path / "k.py", tmp_path / "a.json", draws=1)
    assert r["verdict"] == "PASS" and len(calls) == 1 and r["verifier"] == "v4.4"


def test_fixed_seed_is_replaced_per_draw(monkeypatch, tmp_path):
    calls = fake_runs(monkeypatch, ["PASS", "PASS"])
    SB.audit("softmax", tmp_path / "k.py", tmp_path / "a.json", draws=2, extra_worker_args=("--acceptance-seed", "21"))
    assert calls[1].count("--acceptance-seed") == 1
    assert calls[1][calls[1].index("--acceptance-seed") + 1] == str(SB.draw_seed(1234, 1))


def test_draw_seeds_are_deterministic_and_distinct():
    seeds = [SB.draw_seed(21, i) for i in range(4)]
    assert seeds == [SB.draw_seed(21, i) for i in range(4)] and len(set(seeds)) == 4 and seeds[0] == 21


@pytest.mark.parametrize("v", ["ERROR"])
def test_infra_error_in_a_draw_is_an_error_not_a_fail(monkeypatch, tmp_path, v):
    fake_runs(monkeypatch, ["PASS", v])
    assert SB.audit("softmax", tmp_path / "k.py", tmp_path / "a.json", draws=2)["verdict"] == "ERROR"
