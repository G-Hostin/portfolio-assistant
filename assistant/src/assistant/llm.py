"""Thin gateway over the official Mistral SDK (no LangChain): embeddings, streamed chat, JSON chat.

Every call returns token usage so that the caller can compute and log the cost. A fake
implementation with the same interface is provided for tests and offline runs.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[^\s'\"\\]+", re.IGNORECASE),
    re.compile(r"((?:api[_-]?key|authorization|token)[\"']?\s*[:=]\s*[\"']?)[^\s'\",}\\]+", re.IGNORECASE),
]
_KNOWN_SECRETS: set[str] = set()


def register_secret(value: str | None) -> None:
    """Values that must never appear in logs, journals or API responses."""
    if value and len(value) >= 8:
        _KNOWN_SECRETS.add(value)


def redact(text: str) -> str:
    for secret in _KNOWN_SECRETS:
        text = text.replace(secret, "[redacted]")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(r"\1[redacted]", text)
    return text


class LLMError(RuntimeError):
    """Raised when the provider cannot serve the request (timeout, rate limit, outage).
    The message is redacted: provider errors may echo request headers."""

    def __init__(self, message: str):
        super().__init__(redact(message))


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class StreamDelta:
    text: str = ""
    usage: Usage | None = None
    model: str | None = None


class LLM(Protocol):
    def embed(self, texts: list[str], model: str) -> tuple[np.ndarray, int]: ...

    async def aembed(self, texts: list[str], model: str, timeout_s: float) -> tuple[np.ndarray, int]: ...

    def stream_chat(
        self,
        messages: list[dict],
        model: str,
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
        seed: int | None = None,
    ) -> AsyncIterator[StreamDelta]: ...

    def complete(
        self,
        messages: list[dict],
        model: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = False,
        timeout_s: float = 60.0,
        seed: int | None = None,
        attempts: int = 5,
    ) -> tuple[str, Usage]: ...


def _is_retryable(exc: Exception) -> bool:
    status = getattr(getattr(exc, "raw_response", None), "status_code", None) or getattr(exc, "status_code", None)
    text = str(exc)
    if status in {408, 409, 425, 429, 500, 502, 503, 504}:
        return True
    return any(code in text for code in ("Status 429", "Status 5", "timed out", "Timeout"))


class MistralLLM:
    """Real provider. Retries only the embedding batches (build time); chat fallbacks are handled
    by the service so that they can be logged."""

    EMBED_BATCH = 32

    def __init__(self, api_key: str):
        from mistralai.client import Mistral

        api_key = (api_key or "").strip()
        if not api_key:
            raise LLMError("MISTRAL_API_KEY is not set")
        register_secret(api_key)
        self._client = Mistral(api_key=api_key)

    # ----------------------------------------------------------------- embeddings
    def embed(self, texts: list[str], model: str) -> tuple[np.ndarray, int]:
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), self.EMBED_BATCH):
            batch = texts[start : start + self.EMBED_BATCH]
            for attempt in range(5):
                try:
                    res = self._client.embeddings.create(model=model, inputs=batch, timeout_ms=60_000)
                    break
                except Exception as exc:
                    if attempt == 4 or not _is_retryable(exc):
                        raise LLMError(f"embedding failed: {exc}") from exc
                    time.sleep(2**attempt)
            vectors.extend(d.embedding for d in sorted(res.data, key=lambda d: d.index))
            tokens += res.usage.prompt_tokens or 0
        return np.asarray(vectors, dtype="float32"), tokens

    async def aembed(self, texts: list[str], model: str, timeout_s: float, attempts: int = 2) -> tuple[np.ndarray, int]:
        """Question embedding at serving time: one quick retry on a transient error (429, 5xx, timeout),
        seen once in 45 questions during the evaluation of 2026-10-06."""
        for attempt in range(max(1, attempts)):
            try:
                res = await asyncio.wait_for(
                    self._client.embeddings.create_async(model=model, inputs=texts, timeout_ms=int(timeout_s * 1000)),
                    timeout=timeout_s,
                )
                break
            except Exception as exc:
                retryable = isinstance(exc, TimeoutError) or _is_retryable(exc)
                if not retryable or attempt == attempts - 1:
                    raise LLMError(f"embedding failed: {exc!r}") from exc
                await asyncio.sleep(0.5)
        vecs = [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
        return np.asarray(vecs, dtype="float32"), res.usage.prompt_tokens or 0

    # ----------------------------------------------------------------- chat
    async def stream_chat(
        self,
        messages: list[dict],
        model: str,
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
        seed: int | None = None,
    ) -> AsyncIterator[StreamDelta]:
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_ms=int(timeout_s * 1000),
        )
        if seed is not None:
            kwargs["random_seed"] = seed
        try:
            stream = await asyncio.wait_for(self._client.chat.stream_async(**kwargs), timeout=timeout_s)
        except Exception as exc:
            raise LLMError(f"chat failed: {exc}") from exc
        try:
            async for event in stream:
                data = event.data
                usage = None
                if data.usage is not None:
                    usage = Usage(data.usage.prompt_tokens or 0, data.usage.completion_tokens or 0)
                text = ""
                if data.choices:
                    content = data.choices[0].delta.content
                    text = content if isinstance(content, str) else ""
                yield StreamDelta(text=text, usage=usage, model=data.model)
        except Exception as exc:
            raise LLMError(f"chat stream interrupted: {exc}") from exc

    def complete(
        self,
        messages: list[dict],
        model: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = False,
        timeout_s: float = 60.0,
        seed: int | None = None,
        attempts: int = 5,
    ) -> tuple[str, Usage]:
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_ms=int(timeout_s * 1000),
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if seed is not None:
            kwargs["random_seed"] = seed
        last: Exception | None = None
        for attempt in range(max(1, attempts)):
            try:
                res = self._client.chat.complete(**kwargs)
                usage = Usage(res.usage.prompt_tokens or 0, res.usage.completion_tokens or 0)
                content = res.choices[0].message.content
                return (content if isinstance(content, str) else str(content)), usage
            except Exception as exc:  # noqa: BLE001
                last = exc
                if not _is_retryable(exc) or attempt == attempts - 1:
                    break
                time.sleep(2**attempt)
        raise LLMError(f"chat failed: {last}")


# ============================================================================ fake provider

_WORD = re.compile(r"[a-zà-ÿ0-9]+")


def hashed_embedding(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic bag-of-words vector: similar texts share words, hence similar vectors."""
    vec = np.zeros(dim, dtype="float32")
    for word in _WORD.findall(text.lower()):
        if len(word) < 3:
            continue
        h = int(hashlib.md5(word.encode(), usedforsecurity=False).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(float((vec**2).sum())) or 1.0
    return vec / norm


class FakeLLM:
    """Offline stand-in used by the tests (`ASSISTANT_FAKE_LLM=1` also enables it in the CLI).

    `reply` can be a string or a callable(messages) -> str. `fail` makes every chat call raise.
    """

    def __init__(
        self,
        reply: Any = None,
        fail: bool = False,
        fail_models: set[str] | None = None,
        dim: int = 256,
        delay_s: float = 0.0,
    ):
        self.reply = reply
        self.fail = fail
        self.fail_models = fail_models or set()
        self.dim = dim
        self.delay_s = delay_s
        self.calls: list[dict] = []
        self.embed_calls = 0

    def _answer(self, messages: list[dict]) -> str:
        if callable(self.reply):
            return self.reply(messages)
        if self.reply is not None:
            return self.reply
        return "Gregory built this project [1]. It is described in the portfolio."

    def embed(self, texts: list[str], model: str) -> tuple[np.ndarray, int]:
        self.embed_calls += 1
        return np.stack([hashed_embedding(t, self.dim) for t in texts]), sum(len(t) // 4 for t in texts)

    async def aembed(self, texts: list[str], model: str, timeout_s: float) -> tuple[np.ndarray, int]:
        if self.fail and "embed" in self.fail_models:
            raise LLMError("fake embedding outage")
        return self.embed(texts, model)

    async def stream_chat(self, messages, model, *, max_tokens, temperature, timeout_s, seed=None):
        self.calls.append({"model": model, "messages": messages})
        if self.fail or model in self.fail_models:
            raise LLMError("fake outage")
        text = self._answer(messages)
        words = re.findall(r"\S+\s*", text)
        for word in words:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield StreamDelta(text=word, model=model)
        prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        yield StreamDelta(text="", usage=Usage(prompt_tokens, max(1, len(text) // 4)), model=model)

    def complete(
        self, messages, model, *, max_tokens, temperature=0.0, json_mode=False, timeout_s=60.0, seed=None, attempts=5
    ):
        self.calls.append({"model": model, "messages": messages, "json": json_mode})
        if self.fail or model in self.fail_models:
            raise LLMError("fake outage")
        text = self._answer(messages)
        return text, Usage(sum(len(m["content"]) for m in messages) // 4, len(text) // 4)


def make_llm(settings) -> LLM:
    import os

    if os.environ.get("ASSISTANT_FAKE_LLM") == "1":
        return FakeLLM()
    return MistralLLM(settings.mistral_api_key or "")
