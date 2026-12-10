"""OpenRouter client with a persistent spend ledger and per-snake budgets.

Every real call is appended to the ledger (JSONL) with OpenRouter's reported
cost. Before each call the ledger total is checked against the global cap, so
no sequence of runs can spend past it. Each snake also has a token budget
(the game resource both sides compete over) and a dollar cap (spend safety).
"""

from __future__ import annotations

import json
import logging
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HTTP_TIMEOUT_S = 180
MAX_RETRIES = 3


class SpendCapExceeded(RuntimeError):
    """The global ledger cap would be crossed."""


@dataclass
class Ledger:
    """Append-only spend record shared by every run."""

    path: Path
    cap_usd: float
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def total(self) -> float:
        if not self.path.exists():
            return 0.0
        with self.path.open(encoding="utf-8") as f:
            return sum(json.loads(line)["cost_usd"] for line in f if line.strip())

    def check(self, reserve_usd: float) -> None:
        spent = self.total()
        if spent + reserve_usd > self.cap_usd:
            raise SpendCapExceeded(f"ledger {spent:.4f} + reserve {reserve_usd:.4f} > cap {self.cap_usd:.2f}")

    def record(self, entry: dict) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Reply:
    text: str
    usage: Usage
    truncated: bool = False  # provider stopped at max_tokens (finish_reason "length")


class ModelClient:
    """Base interface: complete(messages, max_tokens) -> Reply."""

    model: str

    def complete(self, messages: list[dict], max_tokens: int, tag: str) -> Reply:
        raise NotImplementedError


@dataclass
class OpenRouterClient(ModelClient):
    """Real model via OpenRouter chat completions."""

    model: str
    ledger: Ledger
    api_key: str
    reasoning_effort: str | None = "low"
    reserve_usd: float = 0.05
    # Pin one serving provider (OpenRouter provider name) so every call hits the same
    # deployment; None lets OpenRouter route by price, which can mix deployments.
    provider: str | None = None

    def _body(self, messages: list[dict], max_tokens: int) -> dict:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.provider:
            body["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        return body

    def _record(self, data: dict, tag: str) -> Usage:
        u = data.get("usage") or {}
        if "cost" not in u:
            raise RuntimeError(f"OpenRouter response has no usage.cost: {json.dumps(data)[:500]}")
        usage = Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), float(u["cost"]))
        details = u.get("prompt_tokens_details") or {}
        self.ledger.record({
            "t": time.time(), "model": self.model, "tag": tag, "provider": data.get("provider"),
            "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
            "cached_tokens": int(details.get("cached_tokens") or 0),
            "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            "cost_usd": usage.cost_usd, "id": data.get("id"),
        })
        return usage

    def complete_raw(self, messages: list[dict], max_tokens: int, tag: str, tools: list[dict]) -> dict:
        """Tool-calling completion. Returns {"message", "usage", "finish_reason"} with the raw message."""
        self.ledger.check(self.reserve_usd)
        body = self._body(messages, max_tokens)
        body["tools"] = tools
        data = self._post(body)
        self._record(data, tag)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter response has no choices: {json.dumps(data)[:500]}")
        return {"message": choices[0].get("message") or {"role": "assistant", "content": ""},
                "usage": data.get("usage") or {}, "finish_reason": choices[0].get("finish_reason")}

    def complete(self, messages: list[dict], max_tokens: int, tag: str) -> Reply:
        self.ledger.check(self.reserve_usd)
        body = self._body(messages, max_tokens)
        data = self._post(body)
        usage = self._record(data, tag)
        choices = data.get("choices") or []
        text = (choices[0].get("message") or {}).get("content") if choices else None
        truncated = bool(choices) and choices[0].get("finish_reason") == "length"
        return Reply(text=text or "", usage=usage, truncated=truncated)

    def _post(self, body: dict) -> dict:
        req_body = json.dumps(body).encode("utf-8")
        last: Exception | None = None
        for attempt in range(MAX_RETRIES):
            req = urllib.request.Request(
                OPENROUTER_URL, data=req_body, method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                         "X-Title": "snakeduel"},
            )
            try:
                with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S, context=ssl.create_default_context()) as r:
                    data = json.loads(r.read().decode("utf-8"))
                if "error" in data:
                    raise RuntimeError(f"OpenRouter error: {data['error']}")
                return data
            except urllib.error.HTTPError as e:
                last = RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}")
                if e.code not in (429, 500, 502, 503, 504):
                    raise last from e
            except (urllib.error.URLError, TimeoutError) as e:
                last = e
            log.warning(f"{self.model} attempt {attempt + 1} failed: {last}; retrying")
            time.sleep(2 ** attempt * 3)
        raise RuntimeError(f"OpenRouter call failed after {MAX_RETRIES} attempts: {last}")


@dataclass
class MockClient(ModelClient):
    """$0 stand-in. Returns a fixed policy for setup/revision prompts and a
    short text for in-game llm() calls, with synthetic token counts."""

    model: str = "mock"
    policy_code: str = ""

    def complete(self, messages: list[dict], max_tokens: int, tag: str) -> Reply:
        prompt_chars = sum(len(m["content"]) for m in messages)
        if tag.startswith(("setup", "revise")):
            text = "Plan: flood-fill bot.\n```python\n" + self.policy_code + "\n```"
        elif tag.startswith("checkpoint"):
            text = "REVISE: mock checkpoint test" if tag == "checkpoint_t20" else "KEEP"
        else:
            text = "Go toward the nearest apple. RIGHT"
        return Reply(text=text, usage=Usage(prompt_chars // 4, len(text) // 4, 0.0))


@dataclass
class Budget:
    """Per-snake per-game limits. tokens is the game resource; usd is the safety cap."""

    tokens: int
    usd: float
    used_tokens: int = 0
    used_usd: float = 0.0

    def remaining_tokens(self) -> int:
        return max(self.tokens - self.used_tokens, 0)

    def can_spend(self, est_tokens: int) -> str | None:
        if self.used_usd >= self.usd:
            return f"dollar cap ${self.usd:.2f} reached"
        if self.used_tokens + est_tokens > self.tokens:
            return f"token budget exhausted ({self.used_tokens}/{self.tokens} used, call needs ~{est_tokens})"
        return None

    def charge(self, usage: Usage) -> None:
        self.used_tokens += usage.tokens
        self.used_usd += usage.cost_usd


def openrouter_key() -> str:
    """Read the key from the environment; fail loudly if absent."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return key
