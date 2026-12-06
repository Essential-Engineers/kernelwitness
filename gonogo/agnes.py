"""Minimal OpenAI-compatible client for the Agnes API (stdlib only).

Config (environment or .env):
  AGNES_API_KEY       required
  AGNES_BASE_URL      default https://apihub.agnes-ai.com/v1  (third-party reported; verify on platform.agnes-ai.com)
  AGNES_MODEL         optional; if unset, picked from GET /models
  AGNES_PRICE_IN_PER_M, AGNES_PRICE_OUT_PER_M   optional USD prices per 1M tokens, for cost reporting
"""
import json
import os
import random
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

RETRY_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
UA = "kernelwitness-gonogo/0.1"


def load_env(*paths):
    for p in paths:
        p = Path(p)
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class AgnesError(RuntimeError):
    pass


class Agnes:
    def __init__(self):
        self.key = os.environ.get("AGNES_API_KEY", "").strip()
        if not self.key:
            raise AgnesError("AGNES_API_KEY is not set (put it in kernelwitness/gonogo/.env)")
        self.base = os.environ.get("AGNES_BASE_URL", "https://apihub.agnes-ai.com/v1").rstrip("/")
        self.price_in = float(os.environ.get("AGNES_PRICE_IN_PER_M", "0") or 0)
        self.price_out = float(os.environ.get("AGNES_PRICE_OUT_PER_M", "0") or 0)
        self.retry_log = []

    def _request(self, method, path, body=None, timeout=300, max_tries=6):
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(1, max_tries + 1):
            req = urllib.request.Request(self.base + path, data=data, method=method, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": UA})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                detail = e.read()[:400].decode(errors="replace")
                if e.code in RETRY_CODES and attempt < max_tries:
                    wait = e.headers.get("Retry-After")
                    wait = float(wait) if wait and wait.replace(".", "").isdigit() else min(90, 3 * 2 ** attempt)
                    wait += random.uniform(0, 1.5)
                    self.retry_log.append({"http": e.code, "attempt": attempt, "wait_s": round(wait, 1)})
                    print(f"    Agnes HTTP {e.code}; retry {attempt}/{max_tries - 1} in {wait:.0f}s")
                    time.sleep(wait)
                    continue
                raise AgnesError(f"HTTP {e.code} on {path}: {detail}")
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
                if attempt < max_tries:
                    wait = min(90, 3 * 2 ** attempt)
                    self.retry_log.append({"error": type(e).__name__, "attempt": attempt, "wait_s": wait})
                    print(f"    Agnes network error ({type(e).__name__}); retry in {wait}s")
                    time.sleep(wait)
                    continue
                raise AgnesError(f"network error on {path}: {e}")
        raise AgnesError("unreachable")

    def models(self):
        d = self._request("GET", "/models", timeout=60)
        return sorted(m.get("id", "") for m in d.get("data", []))

    def pick_model(self):
        if os.environ.get("AGNES_MODEL"):
            return os.environ["AGNES_MODEL"]
        ids = self.models()
        text_ids = [i for i in ids if not re.search(r"image|video|embed|tts|audio|speech", i, re.I)]
        for pat in (r"3\.0.*flash", r"3.*flash", r"flash", r"pro", r"."):
            hits = [i for i in text_ids if re.search(pat, i, re.I)]
            if hits:
                return sorted(hits)[-1]
        raise AgnesError(f"no usable text model in /models: {ids}")

    def chat(self, model, messages, max_tokens=8192, temperature=0.3):
        t0 = time.time()
        d = self._request("POST", "/chat/completions", {
            "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature})
        latency = time.time() - t0
        choice = (d.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        usage = d.get("usage") or {}
        tin, tout = usage.get("prompt_tokens", 0) or 0, usage.get("completion_tokens", 0) or 0
        cost = tin / 1e6 * self.price_in + tout / 1e6 * self.price_out
        return {"content": content, "latency_s": round(latency, 2), "tokens_in": tin, "tokens_out": tout,
                "cost_usd": round(cost, 6), "finish_reason": choice.get("finish_reason"), "model": d.get("model", model)}
