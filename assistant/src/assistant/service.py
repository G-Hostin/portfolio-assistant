"""Question answering service: guardrails → retrieve → generate (streamed) → post-process → log.

The same `AssistantService.run()` async generator feeds the JSON endpoint, the SSE endpoint and the
evaluation, so that what is evaluated is exactly what is served.
"""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from . import metrics
from .config import Settings
from .corpus import find_forbidden
from .index import LoadedIndex, active_version
from .lang import LANGUAGE_NAMES, detect_language
from .llm import LLM, LLMError, Usage
from .pricing import cost_eur
from .prompts import (
    DECLINE_MARKER,
    DEMO_LABEL,
    MESSAGES,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
    format_context,
    looks_like_injection,
)
from .store import Store, hash_ip


class GuardError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class Event:
    """One server-sent event. kinds: meta, delta, replace, done."""

    kind: str
    data: dict[str, Any]


@dataclass
class AskResult:
    interaction_id: str
    answer: str
    sources: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    index_version: str | None
    latency_ms: int
    lang: str
    refused: bool = False
    status: str = "ok"
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    cost_eur: float = 0.0
    ttft_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    model: str | None = None

    def public(self) -> dict[str, Any]:
        return {
            "interaction_id": self.interaction_id,
            "answer": self.answer,
            "sources": self.sources,
            "actions": self.actions,
            "index_version": self.index_version,
            "latency_ms": self.latency_ms,
            "lang": self.lang,
            "refused": self.refused,
            "status": self.status,
        }


# --------------------------------------------------------------------------- stream post-processing


class StreamShaper:
    """Turns raw model tokens into what the visitor sees, while streaming:
    - strips a leading [DECLINE] marker (and records the refusal),
    - rewrites citations [doc-id] into [n] (n = position in the source list),
    - drops citations to ids that were not retrieved (no invented sources)."""

    def __init__(self, allowed_ids: list[str]):
        self.allowed = allowed_ids
        self.cited: list[str] = []
        self.refused = False
        self._head_checked = False
        self._strip_next = False
        self._buf = ""

    _CITATION = re.compile(
        r"\s*[a-z0-9][a-z0-9#-]*(\s*\|[^\[\]|]{0,60})?(\s*[,;]\s*[a-z0-9][a-z0-9#-]*(\s*\|[^\[\]|]{0,60})?)*\s*"
    )

    def _cite(self, raw: str) -> str:
        ids = [x.split("|")[0].split("#")[0].strip() for x in re.split(r"[,;]", raw)]
        out = []
        for doc_id in ids:
            if doc_id in self.allowed:
                if doc_id not in self.cited:
                    self.cited.append(doc_id)
                out.append(f"[{self.cited.index(doc_id) + 1}]")
        return "".join(out)

    def _process(self, text: str, final: bool) -> str:
        out = []
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "[":
                end = text.find("]", i)
                if end == -1:
                    if not final and len(text) - i < 60:
                        self._buf = text[i:]
                        return "".join(out)
                    out.append(text[i:])
                    break
                inner = text[i + 1 : end]
                if self._CITATION.fullmatch(inner) and not inner.strip().isdigit():
                    out.append(self._cite(inner))
                else:
                    out.append(text[i : end + 1])
                i = end + 1
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    def feed(self, delta: str) -> str:
        text = self._buf + delta
        self._buf = ""
        if not self._head_checked:
            stripped = text.lstrip()
            marker = f"[{DECLINE_MARKER}]"
            if len(stripped) < len(marker) and marker.startswith(stripped):
                self._buf = text
                return ""
            self._head_checked = True
            if stripped.upper().startswith(marker):
                self.refused = True
                text = stripped[len(marker) :].lstrip()
                self._strip_next = not text
        elif self._strip_next:
            text = text.lstrip()
            if not text:
                return ""
            self._strip_next = False
        return self._process(text, final=False)

    def flush(self) -> str:
        text, self._buf = self._buf, ""
        if not self._head_checked:
            self._head_checked = True
            if text.strip().upper() == f"[{DECLINE_MARKER}]":
                self.refused = True
                return ""
        return self._process(text, final=True)


def _fold(text: str) -> str:
    """Lowercase, no accents, hyphens as spaces: 'Scoring crédit' and 'credit-scoring' compare equal."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[-_\s]+", " ", text)


def mentions_project(answer: str, doc_id: str, doc: dict[str, Any]) -> bool:
    """True when the answer names a project: its slug, its English or French title, or every word of its
    slug ("API de scoring crédit" -> credit-scoring)."""
    folded = _fold(answer)
    words = set(re.findall(r"[a-z0-9]+", folded))
    names = [doc_id, doc.get("title") or "", *(doc.get("titles") or {}).values()]
    if any(_fold(n) in folded for n in names if n):
        return True
    return all(w in words for w in doc_id.split("-"))


def strip_inline_markup(text: str) -> str:
    """The site panel renders **bold**, paragraphs and "- " lists only: single-star italics, `code`
    marks and Markdown links would show as raw symbols, so they are removed (bold is kept). A link keeps
    its text only: the model once wrote [contact form](contact@gregoryhostin.com)."""
    text = re.sub(r"\[([^\[\]\n]+)\]\((?:mailto:)?[^()\s]*\)", r"\1", text)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    return re.sub(r"(?<![*\w])\*(?![\s*])([^*\n]+?)(?<![\s*])\*(?![*\w])", r"\1", text)


_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def separate_lists(text: str) -> str:
    """Put a blank line before and after each list. The site panel renders a block as a list only when
    every line of the block is an item, so "Intro:\n- a\n- b" would show raw dashes."""
    out: list[str] = []
    prev_item = False
    for line in text.split("\n"):
        item = bool(_LIST_ITEM.match(line))
        if out and out[-1].strip() and line.strip() and item != prev_item:
            out.append("")
        out.append(line)
        prev_item = item if line.strip() else prev_item
    return "\n".join(out)


def tidy(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r" +([.,;:])", r"\1", text)
    text = re.sub(r"\]\s*\[", "][", text)
    return text.strip()


# --------------------------------------------------------------------------- service


class AssistantService:
    def __init__(self, settings: Settings, llm: LLM, store: Store, index: LoadedIndex | None = None):
        self.settings = settings
        self.llm = llm
        self.store = store
        self.index = index
        self._minute: dict[str, deque] = {}
        self._cache: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ index management
    def maybe_reload(self, min_interval_s: float = 10.0) -> None:
        """Pick up a promotion or a rollback (ACTIVE pointer changed) without restarting the service."""
        now = time.monotonic()
        if now - getattr(self, "_last_check", 0.0) < min_interval_s:
            return
        self._last_check = now
        try:
            self.load_active()
        except Exception as exc:  # noqa: BLE001 - keep serving the current index
            import logging

            logging.getLogger("assistant").error("could not load the new active index: %s", exc)

    def load_active(self) -> str | None:
        version = active_version(self.settings.indexes_dir)
        if version and (self.index is None or self.index.version != version):
            self.index = LoadedIndex(self.settings.indexes_dir, version)
            self._cache.clear()
            metrics.ACTIVE_INDEX.clear()
            metrics.ACTIVE_INDEX.labels(version=version).set(1)
        return version

    # ------------------------------------------------------------------ guards
    def check_guards(self, question: str, ip: str | None, day: str) -> str:
        q = (question or "").strip()
        if not q:
            raise GuardError(422, "empty_question", "The question is empty.")
        if len(q) > self.settings.max_question_chars:
            raise GuardError(
                422, "question_too_long", f"The question is limited to {self.settings.max_question_chars} characters."
            )
        ip_hash = hash_ip(ip, self.settings.ip_hash_salt, day)
        now = time.monotonic()
        window = self._minute.setdefault(ip_hash, deque())
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.settings.rate_per_minute:
            metrics.RATE_LIMITED.labels(scope="minute").inc()
            raise GuardError(429, "rate_limited", "Too many questions in a short time: please wait a minute.")
        if self.store.count_for_ip_today(ip_hash, day) >= self.settings.rate_per_day:
            metrics.RATE_LIMITED.labels(scope="day").inc()
            raise GuardError(429, "daily_limit", "Daily question limit reached: please come back tomorrow.")
        window.append(now)
        if len(self._minute) > 10_000:  # keep memory bounded
            for key in [k for k, v in self._minute.items() if not v][:5_000]:
                self._minute.pop(key, None)
        return ip_hash

    # ------------------------------------------------------------------ helpers
    def _sources(self, doc_ids: list[str], lang: str) -> list[dict[str, Any]]:
        out = []
        for doc_id in doc_ids:
            doc = self.index.docs.get(doc_id) if self.index else None
            if doc:
                out.append(
                    {
                        "id": doc_id,
                        "title": (doc.get("titles") or {}).get(lang) or doc["title"],
                        "url": doc["urls"].get(lang) or doc["urls"].get("en"),
                        "type": doc["type"],
                    }
                )
        return out

    def _actions(self, doc_ids: list[str], lang: str) -> list[dict[str, Any]]:
        actions = []
        for doc_id in doc_ids:
            doc = self.index.docs.get(doc_id) if self.index else None
            if doc and doc.get("demo"):
                actions.append(
                    {
                        "type": "open_demo",
                        "slug": doc["demo"],
                        "label": DEMO_LABEL[lang].format(title=(doc.get("titles") or {}).get(lang) or doc["title"]),
                        "url": doc["urls"].get(lang),
                    }
                )
            if len(actions) == 2:
                break
        return actions

    def _cache_key(self, question: str, lang: str) -> tuple:
        norm = re.sub(r"\s+", " ", question.lower()).strip(" ?!.")
        return (self.index.version if self.index else None, lang, norm)

    def _fixed(self, kind: str, lang: str) -> str:
        return MESSAGES[kind][lang].format(contact=self.settings.contact_url(lang))

    # ------------------------------------------------------------------ main flow
    async def run(
        self,
        question: str,
        *,
        lang_hint: str | None = None,
        ip: str | None = None,
        session_id: str | None = None,
        stream: bool = False,
        skip_guards: bool = False,
        use_cache: bool = True,
        log: bool = True,
        seed: int | None = None,
    ) -> AsyncIterator[Event]:
        """Yields Events; the last one is `done` with the full AskResult in data['result']."""
        t0 = time.perf_counter()
        now = datetime.now(UTC)
        day = now.date().isoformat()
        question = (question or "").strip()
        ip_hash = None if skip_guards else self.check_guards(question, ip, day)
        if not skip_guards:
            self.maybe_reload()
        if skip_guards and len(question) > self.settings.max_question_chars:
            raise GuardError(422, "question_too_long", "too long")
        lang = detect_language(question, lang_hint)
        interaction_id = uuid.uuid4().hex
        version = self.index.version if self.index else None
        row: dict[str, Any] = {
            "id": interaction_id,
            "ts": now.isoformat(timespec="seconds"),
            "day": day,
            "ip_hash": ip_hash,
            "session_id": (session_id or "")[:64] or None,
            "lang": lang,
            "question": question,
            "index_version": version,
            "stream": int(stream),
            "guard": None,
            "refused": 0,
            "cached": 0,
        }
        yield Event("meta", {"interaction_id": interaction_id, "lang": lang, "index_version": version})

        result = AskResult(interaction_id, "", [], [], version, 0, lang)

        async def finish(answer: str, status: str, **extra: Any) -> AskResult:
            result.answer = answer
            result.status = status
            result.latency_ms = int((time.perf_counter() - t0) * 1000)
            for key, value in extra.items():
                setattr(result, key, value)
            row.update(
                {
                    "answer": answer,
                    "status": status,
                    "latency_ms": result.latency_ms,
                    "ttft_ms": result.ttft_ms,
                    "refused": int(result.refused),
                    "source_ids": [s["id"] for s in result.sources],
                    "cost_eur": result.cost_eur,
                    "tokens_in": result.tokens_in,
                    "tokens_out": result.tokens_out,
                    "model": result.model,
                    "demo_slug": result.actions[0]["slug"] if result.actions else None,
                }
            )
            if log:
                self.store.log_interaction(row)
            metrics.observe(result, stream=stream)
            return result

        # 1. budget (global, per day)
        if not skip_guards and self.store.cost_for_day(day) >= self.settings.daily_budget_eur:
            row["guard"] = "budget"
            text = self._fixed("budget", lang)
            yield Event("delta", {"text": text})
            yield Event("done", {"result": await finish(text, "budget")})
            return

        # 2. index availability
        if self.index is None:
            row["guard"] = "no_index"
            text = self._fixed("unavailable", lang)
            yield Event("delta", {"text": text})
            yield Event("done", {"result": await finish(text, "no_index")})
            return

        # 3. blatant prompt injection: refused without any LLM call
        if looks_like_injection(question):
            row["guard"] = "injection"
            result.refused = True
            text = self._fixed("injection", lang)
            yield Event("delta", {"text": text})
            yield Event("done", {"result": await finish(text, "ok")})
            return

        # 4. answer cache (suggested questions are asked again and again)
        key = self._cache_key(question, lang)
        if use_cache and key in self._cache:
            stored_at, cached = self._cache[key]
            if time.time() - stored_at < self.settings.answer_cache_ttl_s:
                self._cache.move_to_end(key)
                row["cached"] = 1
                row["top_score"] = cached["top_score"]
                row["chunk_ids"] = cached["chunk_ids"]
                row["scores"] = cached["scores"]
                result.sources, result.actions, result.refused = cached["sources"], cached["actions"], cached["refused"]
                result.ttft_ms = int((time.perf_counter() - t0) * 1000)
                yield Event("delta", {"text": cached["answer"]})
                yield Event("done", {"result": await finish(cached["answer"], "cached")})
                return

        # 5. retrieve
        embed_tokens = 0
        try:
            vecs, embed_tokens = await self.llm.aembed(
                [question], self.index.embed_model, timeout_s=min(5.0, self.settings.llm_timeout_s)
            )
        except LLMError as exc:
            row["error"] = str(exc)[:500]
            text = self._fixed("unavailable", lang)
            yield Event("delta", {"text": text})
            yield Event("done", {"result": await finish(text, "fallback")})
            return
        hits = self.index.search(vecs[0], self.settings.top_k)
        result.retrieved = [
            {
                "chunk_id": h.chunk["id"],
                "doc_id": h.chunk["doc_id"],
                "score": round(h.score, 4),
                "text": h.chunk["text"],
            }
            for h in hits
        ]
        row["chunk_ids"] = [h.chunk["id"] for h in hits]
        row["scores"] = [round(h.score, 4) for h in hits]
        row["top_score"] = round(hits[0].score, 4) if hits else None
        row["embed_tokens"] = embed_tokens
        metrics.RETRIEVAL_TOP_SCORE.observe(hits[0].score if hits else 0)
        embed_cost = cost_eur(self.index.embed_model, embed_tokens)

        # 6. generate (streamed), with a fallback model if the primary one fails before answering
        doc_order = list(dict.fromkeys(h.chunk["doc_id"] for h in hits))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(language=LANGUAGE_NAMES[lang])},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    context=format_context(hits), question=question, language=LANGUAGE_NAMES[lang]
                ),
            },
        ]
        models = [self.settings.chat_model]
        if self.settings.chat_fallback_model and self.settings.chat_fallback_model != self.settings.chat_model:
            models.append(self.settings.chat_fallback_model)
        usage = Usage()
        shaper = StreamShaper(doc_order)
        shown: list[str] = []
        used_model = None
        error = None
        first_error = None
        for model in models:
            emitted_any = False
            try:
                async for delta in self.llm.stream_chat(
                    messages,
                    model,
                    max_tokens=self.settings.max_answer_tokens,
                    temperature=0.2,
                    timeout_s=self.settings.llm_timeout_s,
                    seed=seed,
                ):
                    if delta.usage:
                        usage = delta.usage
                    if delta.text:
                        piece = shaper.feed(delta.text)
                        if piece:
                            if result.ttft_ms is None:
                                result.ttft_ms = int((time.perf_counter() - t0) * 1000)
                            emitted_any = True
                            shown.append(piece)
                            yield Event("delta", {"text": piece})
                used_model = model
                error = None
                break
            except LLMError as exc:
                error = str(exc)[:500]
                first_error = first_error or f"{model}: {error}"
                metrics.LLM_ERRORS.labels(model=model).inc()
                if emitted_any:
                    break  # partial answer already shown: do not restart with another model
                shaper = StreamShaper(doc_order)
                continue
        tail = shaper.flush()
        if tail:
            shown.append(tail)
            yield Event("delta", {"text": tail})
        answer = tidy("".join(shown))
        result.tokens_in, result.tokens_out = usage.tokens_in, usage.tokens_out
        result.model = used_model or models[-1]
        result.cost_eur = round(embed_cost + cost_eur(result.model, usage.tokens_in, usage.tokens_out), 8)

        if used_model is None and not answer:
            row["error"] = error
            text = self._fixed("unavailable", lang)
            yield Event("replace", {"text": text})
            yield Event("done", {"result": await finish(text, "fallback")})
            return

        # 7. output guard: discretion terms must never reach the visitor
        if find_forbidden(answer):
            row["guard"] = "output"
            result.refused = True
            text = self._fixed("output_guard", lang)
            yield Event("replace", {"text": text})
            yield Event("done", {"result": await finish(text, "ok")})
            return

        result.refused = shaper.refused
        if not answer:
            answer = self._fixed("unavailable", lang)
            yield Event("replace", {"text": answer})
        elif (plain := separate_lists(strip_inline_markup(answer))) != answer:
            answer = plain
            yield Event("replace", {"text": answer})
        if result.refused:
            cleaned = tidy(re.sub(r"\s*\[\d+\]", "", answer))
            if cleaned != answer:  # a refusal carries no source: remove the citation marks already sent
                answer = cleaned
                yield Event("replace", {"text": answer})
        else:
            result.sources = self._sources(shaper.cited, lang)
            demo_docs = list(shaper.cited)
            # a project named in the answer but not cited still deserves its demo button
            for doc_id in [*doc_order, *self.index.docs]:
                doc = self.index.docs.get(doc_id) or {}
                if doc.get("demo") and doc_id not in demo_docs and mentions_project(answer, doc_id, doc):
                    demo_docs.append(doc_id)
            result.actions = self._actions(demo_docs, lang)
        if first_error and used_model:
            row["error"] = f"fallback used after {first_error}"[:500]
        status = "ok" if used_model == self.settings.chat_model or used_model is None else "ok_fallback_model"
        final = await finish(answer, status if error is None or used_model else "error")
        if use_cache and final.status == "ok":
            self._cache[key] = (
                time.time(),
                {
                    "answer": answer,
                    "sources": final.sources,
                    "actions": final.actions,
                    "refused": final.refused,
                    "top_score": row["top_score"],
                    "chunk_ids": row["chunk_ids"],
                    "scores": row["scores"],
                },
            )
            while len(self._cache) > 500:
                self._cache.popitem(last=False)
        yield Event("done", {"result": final})

    async def ask(self, question: str, **kwargs: Any) -> AskResult:
        result = None
        async for event in self.run(question, **kwargs):
            if event.kind == "done":
                result = event.data["result"]
        assert result is not None
        return result
