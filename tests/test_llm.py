"""T-AGN-*: model client policy with a fake transport and a fake clock (no network)."""
import json
import socket

import pytest

from kw import llm as A


class Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(round(s, 3))
        self.t += s


def ok(content="```python\ndef kernel_fn(x):\n    return x\n```", tin=100, tout=50):
    return 200, {"model": "test-model", "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": tin, "completion_tokens": tout}}


def scripted(responses):
    calls = []

    def transport(method, url, body, timeout):
        calls.append({"method": method, "url": url, "body": body})
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    transport.calls = calls
    return transport


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    for k in ("API_KEY", "BASE_URL", "MODEL"):
        monkeypatch.delenv("AGNES_" + k, raising=False)
    monkeypatch.setenv("KW_API_KEY", "test-key-not-real")
    monkeypatch.setenv("KW_BASE_URL", "http://llm.invalid/v1")
    monkeypatch.setenv("KW_MODEL", "test-model")


def client(responses, **kw):
    clk = Clock()
    tr = scripted(responses)
    c = A.LLMClient(sleep=clk.sleep, now=clk.now, transport=tr, **kw)
    return c, clk, tr


MSG = [{"role": "user", "content": "hi"}]


def test_pacing_one_in_flight(monkeypatch):  # T-AGN-1
    c, clk, tr = client([ok() for _ in range(4)], rpm=6)
    for i in range(4):
        c.chat(MSG, tag=f"t{i}")
    assert clk.sleeps == [10.0, 10.0, 10.0]  # 6 RPM = one start every 10 s


def test_429_waits_then_succeeds():  # T-AGN-2
    c, clk, tr = client([(429, {"error": "rate"}), (429, {"error": "rate"}), ok()], rpm=0)
    r = c.chat(MSG, tag="a")
    assert [x["status"] for x in r["retries"]] == [429, 429]
    assert clk.sleeps == [60.0, 120.0]
    assert c.first_429 == {"body": {"error": "rate"}}


@pytest.mark.parametrize("code", [402, 403, 400, 401])
def test_fatal_codes_not_retried(code):  # T-AGN-3
    c, clk, tr = client([(code, {"error": "x"})], rpm=0)
    with pytest.raises(A.LLMFatal) as e:
        c.chat(MSG, tag="a")
    assert len(tr.calls) == 1
    if code == 403:
        assert "may not use this model" in str(e.value)


def test_503_exhausts_to_unavailable():  # T-AGN-4
    c, clk, tr = client([(503, "busy")] * 4, rpm=0, max_retries=3)
    with pytest.raises(A.LLMUnavailable):
        c.chat(MSG, tag="a")
    assert clk.sleeps == [1.0, 2.0, 4.0]


def test_network_errors_retried():  # T-AGN-5
    c, clk, tr = client([socket.timeout("t"), ConnectionResetError("r"), ok()], rpm=0)
    r = c.chat(MSG, tag="a")
    assert len(r["retries"]) == 2


@pytest.mark.parametrize("payload,finish", [
    ({"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}, "stop"),
    ({"choices": [{"message": {"content": "```python\ndef kernel_fn(x):"}, "finish_reason": "length"}]}, "length"),
    ({"choices": []}, None),
])
def test_odd_bodies_do_not_crash(payload, finish):  # T-AGN-6
    c, clk, tr = client([(200, payload)], rpm=0)
    r = c.chat(MSG, tag="a")
    assert r["finish_reason"] == finish
    assert isinstance(r["content"], str)


def test_non_json_200_is_retried():
    c, clk, tr = client([(200, "<html>gateway</html>"), ok()], rpm=0)
    assert c.chat(MSG, tag="a")["tokens_in"] == 100


def test_ledger_and_thinking_flag(monkeypatch):  # T-AGN-7, FR-25
    monkeypatch.setenv("KW_PRICE_IN_PER_M", "0.05")
    monkeypatch.setenv("KW_PRICE_OUT_PER_M", "0.15")
    c, clk, tr = client([ok(tin=1000, tout=2000), ok()], rpm=0)
    c.chat(MSG, tag="a", thinking=False)
    assert "chat_template_kwargs" not in tr.calls[0]["body"]  # plain OpenAI request unless thinking is asked for
    c.chat(MSG, tag="b", thinking=True)
    assert tr.calls[1]["body"]["chat_template_kwargs"] == {"enable_thinking": True}
    e = c.ledger[0]
    assert (e["tokens_in"], e["tokens_out"]) == (1000, 2000)
    assert e["cost_usd_list_price"] == pytest.approx(1000 / 1e6 * 0.05 + 2000 / 1e6 * 0.15)
    assert "test-key-not-real" not in json.dumps(c.ledger)


def test_record_then_replay_offline(tmp_path, monkeypatch):  # T-AGN-8
    c, clk, tr = client([ok(content="```python\ndef kernel_fn(x):\n    return 1\n```")], rpm=0, mode="record",
                        record_dir=tmp_path)
    live = c.chat(MSG, tag="softmax/t0/a0")
    saved = list(tmp_path.glob("*.json"))
    assert len(saved) == 1 and "test-key-not-real" not in saved[0].read_text()
    monkeypatch.delenv("KW_API_KEY")
    monkeypatch.delenv("KW_MODEL")  # replay reads the model from the recording

    def no_network(*a, **k):
        raise AssertionError("replay touched the network")
    r = A.LLMClient(mode="replay", record_dir=tmp_path, transport=no_network).chat(MSG, tag="softmax/t0/a0")
    assert r["content"] == live["content"]
    with pytest.raises(A.LLMFatal):
        A.LLMClient(mode="replay", record_dir=tmp_path, transport=no_network).chat(MSG, tag="softmax/t1/a0")


def test_missing_key_is_fatal(monkeypatch):
    monkeypatch.delenv("KW_API_KEY")
    with pytest.raises(A.LLMFatal):
        A.LLMClient()


@pytest.mark.parametrize("var", ["KW_BASE_URL", "KW_MODEL"])
def test_missing_endpoint_or_model_is_fatal(monkeypatch, var):
    monkeypatch.delenv(var)
    with pytest.raises(A.LLMFatal):
        A.LLMClient()


def test_legacy_agnes_names_still_work(monkeypatch):
    for k in ("API_KEY", "BASE_URL", "MODEL"):
        monkeypatch.delenv("KW_" + k)
    monkeypatch.setenv("AGNES_API_KEY", "old-key")
    monkeypatch.setenv("AGNES_BASE_URL", "http://old.invalid/v1/")
    monkeypatch.setenv("AGNES_MODEL", "old-model")
    c = A.LLMClient()
    assert (c.key, c.base, c.model) == ("old-key", "http://old.invalid/v1", "old-model")


def test_replay_finds_recordings_made_with_the_old_thinking_flag(tmp_path):
    body = {"model": "test-model", "messages": MSG, "max_tokens": 8192, "temperature": 0.3,
            "chat_template_kwargs": {"enable_thinking": False}}
    key = A.request_key("softmax/t0/a0", body)
    (tmp_path / f"{key}.json").write_text(json.dumps({"tag": "softmax/t0/a0", "request": body,
                                                       "response": ok(content="old")[1]}))
    r = A.LLMClient(mode="replay", record_dir=tmp_path).chat(MSG, tag="softmax/t0/a0", thinking=False)
    assert r["content"] == "old" and r["key"] == key
