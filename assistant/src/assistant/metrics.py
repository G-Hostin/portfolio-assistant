"""Prometheus metrics exposed on GET /metrics."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

QUESTIONS = Counter(
    "assistant_questions_total",
    "Questions received, by outcome",
    ["status", "lang", "refused", "stream"],
    registry=REGISTRY,
)
LATENCY = Histogram(
    "assistant_latency_seconds",
    "End-to-end answer latency",
    buckets=(0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13, 20),
    registry=REGISTRY,
)
TTFT = Histogram(
    "assistant_time_to_first_token_seconds",
    "Time until the first answer token is sent",
    buckets=(0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10),
    registry=REGISTRY,
)
COST = Counter("assistant_cost_eur_total", "Mistral spending in euros", registry=REGISTRY)
TOKENS = Counter("assistant_tokens_total", "LLM tokens", ["direction"], registry=REGISTRY)
RETRIEVAL_TOP_SCORE = Histogram(
    "assistant_retrieval_top_score",
    "Cosine similarity of the best retrieved passage",
    buckets=(0.5, 0.6, 0.65, 0.7, 0.72, 0.75, 0.8, 0.85, 0.9, 1.0),
    registry=REGISTRY,
)
RATE_LIMITED = Counter("assistant_rate_limited_total", "Requests rejected by rate limits", ["scope"], registry=REGISTRY)
LLM_ERRORS = Counter("assistant_llm_errors_total", "Provider errors (timeouts, 429, 5xx)", ["model"], registry=REGISTRY)
FEEDBACK = Counter("assistant_feedback_total", "Visitor feedback", ["rating"], registry=REGISTRY)
ACTIVE_INDEX = Gauge("assistant_active_index_info", "Index version in service", ["version"], registry=REGISTRY)
BUDGET_LEFT = Gauge("assistant_daily_budget_left_eur", "Budget left for today (EUR)", registry=REGISTRY)


def observe(result, stream: bool) -> None:
    QUESTIONS.labels(
        status=result.status,
        lang=result.lang,
        refused=str(bool(result.refused)).lower(),
        stream=str(bool(stream)).lower(),
    ).inc()
    if result.status in {"ok", "ok_fallback_model"}:
        LATENCY.observe(result.latency_ms / 1000)
        if result.ttft_ms is not None:
            TTFT.observe(result.ttft_ms / 1000)
    COST.inc(result.cost_eur or 0)
    TOKENS.labels(direction="in").inc(result.tokens_in or 0)
    TOKENS.labels(direction="out").inc(result.tokens_out or 0)
