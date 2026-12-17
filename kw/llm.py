"""Client for any OpenAI-compatible chat completions API: pacing, retries, cost ledger, record/replay. Stdlib only.

Config (environment, or a .env file passed to load_env). The older AGNES_* names are still read as fallbacks.
  KW_API_KEY           required in live/record mode; never logged or stored
  KW_BASE_URL          required in live/record mode, e.g. https://api.openai.com/v1 or http://localhost:8000/v1 (vLLM)
  KW_MODEL             required in live/record mode; in replay mode it defaults to the model in the recording
  KW_RPM               client-side pacing, default 6 requests/minute
  KW_PRICE_IN_PER_M / KW_PRICE_OUT_PER_M   USD per 1M tokens for the cost column (default 0: not tracked)

Error policy:
  429           rate limited: wait 60 s, then back off (x2) up to max_retries
  500/502/503/504, timeouts, resets: back off 1, 2, 4, 8 ... s up to max_retries
  402           quota/balance exhausted: fatal, no retry
  403           model not permitted for this key: fatal, no retry
  other 4xx     fatal (bad request)
After max_retries the call raises LLMUnavailable; the caller pauses the run without losing state.

Modes: "live" (network), "record" (network + save every exchange), "replay" (no network: serve saved exchanges).
A recording is keyed by the request body, which includes the model name, so replay needs the recorded model.
"""
import hashlib
import json
import os
import pathlib
import socket
import time
import urllib.error
import urllib.request

UA = "kernelwitness/0.2"
RETRY_5XX = {500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class LLMFatal(LLMError):
    """Not retryable (bad key, quota, model not permitted, bad request)."""


class LLMUnavailable(LLMError):
    """Retries exhausted; the service is down or rate limiting persistently."""


def load_env(*paths):
    for p in paths:
        p = pathlib.Path(p)
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def env(name):
    """KW_<name>, falling back to the older AGNES_<name>."""
    return (os.environ.get("KW_" + name) or os.environ.get("AGNES_" + name) or "").strip()


def has_key(*env_files):
    """True if an API key is in the environment or in one of the given .env files (without loading them)."""
    if env("API_KEY"):
        return True
    names = ("KW_API_KEY=", "AGNES_API_KEY=")
    for p in env_files:
        p = pathlib.Path(p)
        if p.is_file():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line.startswith(names) and line.split("=", 1)[1].strip().strip('"').strip("'"):
                    return True
    return False


def recorded_model(record_dir):
    """The model named in a recording folder (replay needs it to rebuild the request keys)."""
    for f in sorted(pathlib.Path(record_dir).glob("*.json")) if record_dir else []:
        try:
            m = json.loads(f.read_text()).get("request", {}).get("model")
        except (ValueError, OSError):
            continue
        if m:
            return m
    return ""


def request_key(tag, body):
    blob = json.dumps({"tag": tag, "body": body}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


class LLMClient:
    def __init__(self, mode="live", record_dir=None, rpm=None, max_retries=6, timeout=180, wait_429=60.0,
                 sleep=time.sleep, now=time.monotonic, base_url=None, model=None, transport=None):
        assert mode in ("live", "record", "replay")
        self.mode = mode
        self.record_dir = pathlib.Path(record_dir) if record_dir else None
        if mode != "live" and not self.record_dir:
            raise LLMError(f"mode {mode!r} needs record_dir")
        self.key = env("API_KEY")
        if mode != "replay" and not self.key:
            raise LLMFatal("KW_API_KEY is not set (put it in .env; never commit it)")
        self.base = (base_url or env("BASE_URL")).rstrip("/")
        self.model = model or env("MODEL") or (recorded_model(self.record_dir) if mode == "replay" else "")
        if mode != "replay" and not (self.base and self.model):
            raise LLMFatal("set KW_BASE_URL and KW_MODEL (any OpenAI-compatible endpoint), see .env.example")
        self.rpm = float(rpm if rpm is not None else (env("RPM") or 6))
        self.price_in = float(env("PRICE_IN_PER_M") or 0)
        self.price_out = float(env("PRICE_OUT_PER_M") or 0)
        self.max_retries, self.timeout, self.wait_429 = max_retries, timeout, wait_429
        self.sleep, self.now = sleep, now
        self.transport = transport or self._urllib
        self._last_start = None
        self.ledger = []  # one entry per chat() call
        self.first_429 = None

    # ------------------------------------------------------------------ transport
    def _urllib(self, method, url, body, timeout):
        """Returns (status, parsed_json_or_text). Raises OSError subclasses on network failure."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            raw = e.read()[:2000].decode(errors="replace")
            try:
                return e.code, json.loads(raw)
            except ValueError:
                return e.code, raw

    def _pace(self):
        gap = 60.0 / self.rpm if self.rpm > 0 else 0.0
        if self._last_start is not None:
            wait = self._last_start + gap - self.now()
            if wait > 0:
                self.sleep(wait)
        self._last_start = self.now()

    def _call(self, method, path, body):
        """One logical request with the retry policy. Returns (json, retries list)."""
        retries = []
        backoff_5xx = 1.0
        wait_429 = self.wait_429
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                status, payload = self.transport(method, self.base + path, body, self.timeout)
            except (OSError, socket.timeout) as e:  # URLError, timeouts, resets
                status, payload = None, f"{type(e).__name__}: {e}"
            if status is not None and 200 <= status < 300 and isinstance(payload, dict):
                return payload, retries
            if status == 200:  # 200 but not JSON
                status, payload = "bad_json", str(payload)[:300]
            if status in (402, 403) or (isinstance(status, int) and 400 <= status < 500 and status not in (408, 409, 425, 429)):
                hint = {402: "quota or balance exhausted", 403: "this key may not use this model"}
                raise LLMFatal(f"HTTP {status}: {hint.get(status, 'request rejected')}: {str(payload)[:300]}")
            if status == 429 and self.first_429 is None:
                self.first_429 = {"body": payload if isinstance(payload, (dict, str)) else str(payload)}
            if attempt == self.max_retries:
                break
            if status == 429:
                wait = wait_429
                wait_429 *= 2
            else:
                wait = backoff_5xx
                backoff_5xx *= 2
            retries.append({"status": status, "wait_s": wait, "detail": str(payload)[:200]})
            self.sleep(wait)
        raise LLMUnavailable(f"model API unavailable after {len(retries) + 1} tries; last status {status}: {str(payload)[:200]}")

    # ------------------------------------------------------------------ public API
    def models(self):
        payload, _ = self._call("GET", "/models", None)
        return sorted(m.get("id", "") for m in payload.get("data", []))

    def chat(self, messages, tag, max_tokens=8192, temperature=0.3, thinking=None):
        """tag identifies the call site (e.g. 'softmax/t0/a2') so identical prompts in different trials
        are recorded separately. thinking=None sends a plain OpenAI request; True/False also sends
        chat_template_kwargs.enable_thinking (vLLM/SGLang chat-template switch, e.g. for Qwen3-style models).
        Returns a dict with content, usage, latency and retry info."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        key = request_key(tag, body)
        rec_path = self.record_dir / f"{key}.json" if self.record_dir else None
        t0 = time.time()
        if self.mode == "replay":
            if not rec_path.exists() and thinking is None:
                # recordings made by kernelwitness 0.2 always sent enable_thinking=False
                old = request_key(tag, {**body, "chat_template_kwargs": {"enable_thinking": False}})
                if (self.record_dir / f"{old}.json").exists():
                    key, rec_path = old, self.record_dir / f"{old}.json"
            if not rec_path.exists():
                raise LLMFatal(f"replay: no recorded response for {tag} ({key})")
            saved = json.loads(rec_path.read_text())
            payload, retries, latency = saved["response"], saved.get("retries", []), saved.get("latency_s", 0.0)
        else:
            payload, retries = self._call("POST", "/chat/completions", body)
            latency = round(time.time() - t0, 2)
            if self.mode == "record":
                self.record_dir.mkdir(parents=True, exist_ok=True)
                rec_path.write_text(json.dumps({"tag": tag, "request": body, "response": payload,
                                                "retries": retries, "latency_s": latency}, indent=1))
        choice = (payload.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = payload.get("usage") or {}
        tin, tout = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        entry = {"tag": tag, "key": key, "model": payload.get("model", self.model), "mode": self.mode,
                 "latency_s": latency, "tokens_in": tin, "tokens_out": tout,
                 "cost_usd_list_price": round(tin / 1e6 * self.price_in + tout / 1e6 * self.price_out, 6),
                 "finish_reason": choice.get("finish_reason"), "retries": retries}
        self.ledger.append(entry)
        return {**entry, "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or ""}
