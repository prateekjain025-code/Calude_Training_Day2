"""OpenRouter client. The API key is passed per call from the UI session and never stored/logged/persisted."""
from __future__ import annotations

import time

import httpx

from .telemetry import Telemetry

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/auth/key"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
DEFAULT_MODEL = "openai/gpt-4o-mini"

# Curated defaults for the UI dropdowns (users can also fetch the live list or enter a custom id).
TRIAGE_MODELS = ["qwen/qwen-2.5-7b-instruct", "meta-llama/llama-3.2-3b-instruct", "mistralai/mistral-7b-instruct", "google/gemma-2-9b-it"]
SONNET_MODEL = "anthropic/claude-sonnet-5.5"  # OpenRouter slug; verify with "Fetch live model list" or use the custom id
SYNTHESIS_MODELS = [SONNET_MODEL, "openai/gpt-4o-mini", "anthropic/claude-3.5-haiku", "google/gemini-flash-1.5", "meta-llama/llama-3.1-70b-instruct",
                    "qwen/qwen-2.5-72b-instruct"]


class LLMError(RuntimeError):
    """Sanitized error: never contains request headers or the API key."""


class OpenRouterClient:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, timeout: float = 60.0, retries: int = 3,
                 http: httpx.Client | None = None, telemetry: Telemetry | None = None, purpose: str = "chat", sleep=None):
        if not api_key:
            raise LLMError("OpenRouter API key is required")
        self._key = api_key
        self.model = model
        self.retries = retries
        self.telemetry = telemetry
        self.purpose = purpose
        self._sleep = sleep  # injectable retry sleeper (tests/audits pass a recorder; never patch the global time.sleep)
        self._http = http or httpx.Client(timeout=timeout)

    def _wait(self, seconds: float) -> None:
        (self._sleep or time.sleep)(seconds)

    def _record(self, status: str, t0: float, http_status: int | None, usage: dict | None = None) -> None:
        if self.telemetry is None:
            return
        u = usage or {}
        self.telemetry.record(purpose=self.purpose, model=self.model, status=status, http_status=http_status,
                              latency_ms=(time.perf_counter() - t0) * 1000, prompt_tokens=u.get("prompt_tokens", 0),
                              completion_tokens=u.get("completion_tokens", 0), cost_usd=u.get("cost"))

    def chat(self, system: str, user: str, max_tokens: int = 700, temperature: float = 0.0) -> str:
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens, "usage": {"include": True},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        t0 = time.perf_counter()
        last, last_status = "unknown error", None
        for attempt in range(self.retries):
            try:
                r = self._http.post(OPENROUTER_CHAT_URL, json=body, headers={
                    "Authorization": f"Bearer {self._key}", "X-Title": "Healthcare RAG"})
                last_status = r.status_code
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}"
                    self._wait(2 ** attempt)  # exponential backoff: 1s, 2s, 4s
                    continue
                if r.status_code >= 400:
                    self._record("error", t0, r.status_code)
                    raise LLMError(f"OpenRouter returned HTTP {r.status_code}")
                data = r.json()
                text = data["choices"][0]["message"]["content"]
                self._record("ok", t0, r.status_code, data.get("usage") if isinstance(data.get("usage"), dict) else None)
                return text
            except httpx.HTTPError as e:
                last = type(e).__name__
                self._wait(2 ** attempt)
            except (KeyError, IndexError, ValueError, TypeError) as e:
                self._record("error", t0, last_status)
                raise LLMError(f"Malformed OpenRouter response ({type(e).__name__})") from None
        self._record("rate_limited" if last_status == 429 else "error", t0, last_status)
        raise LLMError(f"OpenRouter request failed after {self.retries} attempts ({last})")

    def check_key(self) -> dict:
        """Test Connection: GET /auth/key. Returns only sanitized status data (never the key or its label)."""
        t0 = time.perf_counter()
        status, http_status, info = "error", None, {}
        for attempt in range(2):
            try:
                r = self._http.get(OPENROUTER_KEY_URL, headers={"Authorization": f"Bearer {self._key}"})
                http_status = r.status_code
                if r.status_code == 429:
                    status = "rate_limited"
                    self._wait(2 ** attempt)
                    continue
                if r.status_code in (401, 403):
                    status = "invalid_key"
                elif r.status_code == 200:
                    d = r.json().get("data", {}) if isinstance(r.json(), dict) else {}
                    status = "ok"
                    info = {"usage": d.get("usage"), "limit": d.get("limit"), "is_free_tier": d.get("is_free_tier")}
                else:
                    status = "error"
                break
            except (httpx.HTTPError, ValueError) as e:
                status = "network_error"
                info = {"error": type(e).__name__}
                self._wait(2 ** attempt)
        if self.telemetry is not None:
            self.telemetry.record(purpose="test_connection", model="-", status="ok" if status == "ok" else status, http_status=http_status,
                                  latency_ms=(time.perf_counter() - t0) * 1000)
        return {"status": status, "http_status": http_status, **info}


def fetch_model_ids(timeout: float = 10.0, http: httpx.Client | None = None) -> list[str]:
    """Public OpenRouter model catalogue (no key needed). Returns [] on any failure."""
    try:
        r = (http or httpx.Client(timeout=timeout)).get(OPENROUTER_MODELS_URL)
        r.raise_for_status()
        return sorted({m["id"] for m in r.json().get("data", []) if isinstance(m, dict) and "id" in m})
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return []
