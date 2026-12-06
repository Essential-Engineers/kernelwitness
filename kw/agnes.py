"""Agnes API client: pacing, retries, cost ledger, record/replay. Stdlib only.

Config (environment, or a .env file passed to load_env):
  AGNES_API_KEY        required in live/record mode; never logged or stored
  AGNES_BASE_URL       default https://apihub.agnes-ai.com/v1
  AGNES_MODEL          default agnes-3.0-flash
  AGNES_RPM            client-side pacing, default 6 requests/minute (free-tier limits are "dynamic")
  AGNES_PRICE_IN_PER_M / AGNES_PRICE_OUT_PER_M   list prices for the cost column (default 0.05 / 0.15)

Error policy (from the Agnes error-code docs):
  429           rate limited: wait 60 s, then back off (x2) up to max_retries
  500/502/503/504, timeouts, resets: back off 1, 2, 4, 8 ... s up to max_retries
  402           quota/balance exhausted: fatal, no retry
  403           model not permitted for this account: fatal, no retry (free tier = Flash only)
  other 4xx     fatal (bad request)
After max_retries the call raises AgnesUnavailable; the caller pauses the run without losing state.

Modes: "live" (network), "record" (network + save every exchange), "replay" (no network: serve saved exchanges).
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


class AgnesError(RuntimeError):
    pass


class AgnesFatal(AgnesError):
    """Not retryable (bad key, quota, model not permitted, bad request)."""


class AgnesUnavailable(AgnesError):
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


def request_key(tag, body):
    blob = json.dumps({"tag": tag, "body": body}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


class Agnes:
    def __init__(self, mode="live", record_dir=None, rpm=None, max_retries=6, timeout=180, wait_429=60.0,
                 sleep=time.sleep, now=time.monotonic, base_url=None, model=None, transport=None):
        assert mode in ("live", "record", "replay")
        self.mode = mode
        self.record_dir = pathlib.Path(record_dir) if record_dir else None
        if mode != "live" and not self.record_dir:
            raise AgnesError(f"mode {mode!r} needs record_dir")
        self.key = os.environ.get("AGNES_API_KEY", "").strip()
        if mode != "replay" and not self.key:
            raise AgnesFatal("AGNES_API_KEY is not set (put it in .env; never commit it)")
        self.base = (base_url or os.environ.get("AGNES_BASE_URL") or "https://apihub.agnes-ai.com/v1").rstrip("/")
        self.model = model or os.environ.get("AGNES_MODEL") or "agnes-3.0-flash"
        self.rpm = float(rpm if rpm is not None else (os.environ.get("AGNES_RPM") or 6))
        self.price_in = float(os.environ.get("AGNES_PRICE_IN_PER_M") or 0.05)
        self.price_out = float(os.environ.get("AGNES_PRICE_OUT_PER_M") or 0.15)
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
                hint = {402: "quota or balance exhausted", 403: "this account may not use this model (the free tier covers Flash models only)"}
                raise AgnesFatal(f"HTTP {status}: {hint.get(status, 'request rejected')}: {str(payload)[:300]}")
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
        raise AgnesUnavailable(f"Agnes unavailable after {len(retries) + 1} tries; last status {status}: {str(payload)[:200]}")

    # ------------------------------------------------------------------ public API
    def models(self):
        payload, _ = self._call("GET", "/models", None)
        return sorted(m.get("id", "") for m in payload.get("data", []))

    def chat(self, messages, tag, max_tokens=8192, temperature=0.3, thinking=False):
        """tag identifies the call site (e.g. 'softmax/t0/a2') so identical prompts in different trials
        are recorded separately. Returns a dict with content, usage, latency and retry info."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        key = request_key(tag, body)
        rec_path = self.record_dir / f"{key}.json" if self.record_dir else None
        t0 = time.time()
        if self.mode == "replay":
            if not rec_path.exists():
                raise AgnesFatal(f"replay: no recorded response for {tag} ({key})")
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
