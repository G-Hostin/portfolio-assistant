"""SQLite journal: interactions, feedback and log re-evaluations. GDPR: salted IP hash, 90-day purge."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    day TEXT NOT NULL,
    ip_hash TEXT,
    session_id TEXT,
    lang TEXT,
    question TEXT,
    answer TEXT,
    source_ids TEXT,
    chunk_ids TEXT,
    scores TEXT,
    top_score REAL,
    index_version TEXT,
    model TEXT,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    embed_tokens INTEGER DEFAULT 0,
    cost_eur REAL DEFAULT 0,
    latency_ms INTEGER,
    ttft_ms INTEGER,
    refused INTEGER DEFAULT 0,
    guard TEXT,
    status TEXT,
    cached INTEGER DEFAULT 0,
    stream INTEGER DEFAULT 0,
    demo_slug TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS ix_interactions_day ON interactions(day);
CREATE INDEX IF NOT EXISTS ix_interactions_ip_day ON interactions(ip_hash, day);
CREATE TABLE IF NOT EXISTS feedback (
    interaction_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    rating INTEGER NOT NULL,
    comment TEXT
);
CREATE TABLE IF NOT EXISTS judgements (
    interaction_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    judge_model TEXT,
    faithfulness REAL,
    relevance REAL,
    notes TEXT
);
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


def hash_ip(ip: str | None, salt: str, day: str) -> str:
    """Salted, day-scoped hash: enough for per-day rate limits, useless to follow a visitor over days."""
    raw = f"{salt}|{day}|{ip or 'unknown'}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------ writes
    def log_interaction(self, row: dict[str, Any]) -> None:
        row = dict(row)
        for key in ("source_ids", "chunk_ids", "scores"):
            if key in row and not isinstance(row[key], str):
                row[key] = json.dumps(row[key])
        cols = ",".join(row)
        marks = ",".join("?" * len(row))
        with self._lock:
            self.conn.execute(f"INSERT OR REPLACE INTO interactions ({cols}) VALUES ({marks})", list(row.values()))
            self.conn.commit()

    def add_feedback(self, interaction_id: str, rating: int, comment: str | None) -> bool:
        with self._lock:
            exists = self.conn.execute("SELECT 1 FROM interactions WHERE id=?", (interaction_id,)).fetchone()
            if not exists:
                return False
            self.conn.execute(
                "INSERT OR REPLACE INTO feedback (interaction_id, ts, rating, comment) VALUES (?,?,?,?)",
                (interaction_id, utcnow().isoformat(timespec="seconds"), rating, comment),
            )
            self.conn.commit()
        return True

    def add_judgement(
        self, interaction_id: str, judge_model: str, faithfulness: float | None, relevance: float | None, notes: str
    ) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO judgements VALUES (?,?,?,?,?,?)",
                (interaction_id, utcnow().isoformat(timespec="seconds"), judge_model, faithfulness, relevance, notes),
            )
            self.conn.commit()

    def purge(self, retention_days: int, now: datetime | None = None) -> dict[str, int]:
        cutoff = ((now or utcnow()) - timedelta(days=retention_days)).isoformat(timespec="seconds")
        with self._lock:
            old = [r[0] for r in self.conn.execute("SELECT id FROM interactions WHERE ts < ?", (cutoff,))]
            n_fb = self.conn.execute("DELETE FROM feedback WHERE ts < ?", (cutoff,)).rowcount
            n_j = self.conn.execute("DELETE FROM judgements WHERE ts < ?", (cutoff,)).rowcount
            for i in range(0, len(old), 500):
                part = old[i : i + 500]
                marks = ",".join("?" * len(part))
                n_fb += self.conn.execute(f"DELETE FROM feedback WHERE interaction_id IN ({marks})", part).rowcount
                n_j += self.conn.execute(f"DELETE FROM judgements WHERE interaction_id IN ({marks})", part).rowcount
            n_i = self.conn.execute("DELETE FROM interactions WHERE ts < ?", (cutoff,)).rowcount
            self.conn.commit()
        return {"interactions": n_i, "feedback": n_fb, "judgements": n_j}

    # ------------------------------------------------------------------ reads
    def count_for_ip_today(self, ip_hash: str, day: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM interactions WHERE ip_hash=? AND day=? AND status != 'rate_limited'",
            (ip_hash, day),
        ).fetchone()
        return int(row[0])

    def cost_for_day(self, day: str) -> float:
        row = self.conn.execute("SELECT COALESCE(SUM(cost_eur),0) FROM interactions WHERE day=?", (day,)).fetchone()
        return float(row[0])

    def get_interaction(self, interaction_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM interactions WHERE id=?", (interaction_id,)).fetchone()
        return dict(row) if row else None

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(sql, params)]

    def close(self) -> None:
        self.conn.close()


# ---------------------------------------------------------------------- aggregates


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def window_stats(
    store: Store, since_day: str, until_day: str | None = None, low_score_threshold: float = 0.72
) -> dict[str, Any]:
    until = until_day or "9999-12-31"
    rows = store.query(
        "SELECT status, refused, latency_ms, ttft_ms, cost_eur, top_score, cached, demo_slug FROM interactions"
        " WHERE day >= ? AND day <= ? AND status != 'rate_limited'",
        (since_day, until),
    )
    answered = [r for r in rows if r["status"] in {"ok", "cached"} and not r["refused"]]
    fb = store.query(
        "SELECT f.rating FROM feedback f JOIN interactions i ON i.id = f.interaction_id"
        " WHERE i.day >= ? AND i.day <= ?",
        (since_day, until),
    )
    scored = [r for r in rows if r["top_score"] is not None and r["status"] not in {"budget"}]
    latencies = [r["latency_ms"] for r in rows if r["latency_ms"] is not None and not r["cached"]]
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None and not r["cached"]]
    up = sum(1 for f in fb if f["rating"] > 0)
    return {
        "questions": len(rows),
        "answered": len(answered),
        "refusal_rate": _rate(sum(1 for r in rows if r["refused"]), len(rows)),
        "fallback_rate": _rate(sum(1 for r in rows if r["status"] in {"fallback", "error"}), len(rows)),
        "budget_blocked": sum(1 for r in rows if r["status"] == "budget"),
        "cache_hits": sum(1 for r in rows if r["cached"]),
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "ttft_p50_ms": percentile(ttfts, 0.5),
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "cost_eur": round(sum(r["cost_eur"] or 0 for r in rows), 6),
        "cost_per_question_eur": round(sum(r["cost_eur"] or 0 for r in rows) / len(rows), 6) if rows else None,
        "low_retrieval_rate": _rate(sum(1 for r in scored if r["top_score"] < low_score_threshold), len(scored)),
        "demo_offer_rate": _rate(sum(1 for r in answered if r["demo_slug"]), len(answered)),
        "feedback_count": len(fb),
        "thumbs_up_rate": _rate(up, len(fb)),
    }


def daily_series(store: Store, days: int = 30) -> list[dict[str, Any]]:
    since = (utcnow() - timedelta(days=days - 1)).date().isoformat()
    rows = store.query(
        "SELECT day, COUNT(*) AS questions, SUM(cost_eur) AS cost_eur, SUM(refused) AS refused,"
        " GROUP_CONCAT(latency_ms) AS lat FROM interactions WHERE day >= ? AND status != 'rate_limited'"
        " GROUP BY day ORDER BY day",
        (since,),
    )
    out = []
    for r in rows:
        lat = [int(x) for x in (r.pop("lat") or "").split(",") if x]
        r["latency_p50_ms"] = percentile(lat, 0.5)
        r["latency_p95_ms"] = percentile(lat, 0.95)
        r["cost_eur"] = round(r["cost_eur"] or 0, 6)
        fb = store.query(
            "SELECT SUM(f.rating > 0) AS up, SUM(f.rating < 0) AS down FROM feedback f"
            " JOIN interactions i ON i.id=f.interaction_id WHERE i.day = ?",
            (r["day"],),
        )[0]
        r["thumbs_up"], r["thumbs_down"] = fb["up"] or 0, fb["down"] or 0
        out.append(r)
    return out


def top_questions(store: Store, since_day: str, limit: int = 10) -> list[dict[str, Any]]:
    return store.query(
        "SELECT LOWER(TRIM(question)) AS question, COUNT(*) AS n FROM interactions WHERE day >= ?"
        " AND status != 'rate_limited' GROUP BY LOWER(TRIM(question)) ORDER BY n DESC LIMIT ?",
        (since_day, limit),
    )


def corpus_gaps(store: Store, since_day: str, threshold: float, limit: int = 20) -> list[dict[str, Any]]:
    """Questions whose best passage is weakly related: candidates for new corpus content."""
    return store.query(
        "SELECT ts, lang, question, top_score, refused, index_version FROM interactions WHERE day >= ?"
        " AND top_score IS NOT NULL AND top_score < ? AND guard IS NULL ORDER BY top_score ASC LIMIT ?",
        (since_day, threshold, limit),
    )


def recent_feedback(store: Store, limit: int = 20) -> list[dict[str, Any]]:
    return store.query(
        "SELECT f.ts, f.rating, f.comment, i.question, i.answer FROM feedback f JOIN interactions i"
        " ON i.id = f.interaction_id ORDER BY f.ts DESC LIMIT ?",
        (limit,),
    )
