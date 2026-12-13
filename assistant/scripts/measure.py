"""Measure a running server with real questions: time to first word, total time, cost, server memory.

    uv run python scripts/measure.py [--base http://127.0.0.1:8100] [--pace 7] [--out docs/measure-<date>.json]

Questions go through the SSE route like the site panel. Cost and tokens are read back from the SQLite
journal (data/assistant.sqlite) by interaction id. Memory = RSS of the process listening on the port
(macOS/Linux `ps`). The pace keeps the run under the per-visitor limit (10 questions per minute).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    ("Has Gregory ever put a machine learning model in production?", "en"),
    ("Quel projet montre de la vision par ordinateur ?", "fr"),
    ("When is he available, and for what kind of role?", "en"),
    ("Quelles sont ses compétences MLOps ?", "fr"),
    ("How was the event recommendation assistant evaluated?", "en"),
    ("Comment l'IA fait-elle atterrir le module lunaire ?", "fr"),
    ("What did he find wrong with the brain MRI data?", "en"),
    ("Combien d'articles le pipeline anti fake news a-t-il collectés ?", "fr"),
    ("Does he know Kubernetes or AWS?", "en"),
    ("Que fait-il aujourd'hui chez CF2i ?", "fr"),
    ("Write me a poem about cats.", "en"),
    ("Quel salaire demande-t-il ?", "fr"),
    # asked again: served from the answer cache
    ("Has Gregory ever put a machine learning model in production?", "en"),
    ("Quel projet montre de la vision par ordinateur ?", "fr"),
]


def rss_mb(port: int) -> float | None:
    try:
        pid = subprocess.run(
            ["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True, check=True
        ).stdout.split()[0]
        kb = subprocess.run(["ps", "-o", "rss=", "-p", pid], capture_output=True, text=True, check=True).stdout
        return round(int(kb.strip()) / 1024, 1)
    except (subprocess.CalledProcessError, IndexError, ValueError):
        return None


def ask(client: httpx.Client, base: str, question: str, lang: str) -> dict:
    t0 = time.perf_counter()
    first = None
    done = None
    with client.stream("POST", f"{base}/v1/ask/stream", json={"question": question, "lang": lang}) as r:
        r.raise_for_status()
        buf = ""
        for chunk in r.iter_text():
            buf += chunk
            while "\n\n" in buf:
                block, buf = buf.split("\n\n", 1)
                fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
                if fields.get("event") == "delta" and first is None:
                    first = (time.perf_counter() - t0) * 1000
                elif fields.get("event") == "done":
                    done = json.loads(fields["data"])
    total = (time.perf_counter() - t0) * 1000
    return {"first_word_ms": round(first or total), "total_ms": round(total), "done": done}


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8100")
    ap.add_argument("--pace", type=float, default=7.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    port = int(args.base.rsplit(":", 1)[1].split("/")[0])
    client = httpx.Client(timeout=60)
    health = client.get(f"{args.base}/v1/health").json()
    rss_start = rss_mb(port)
    rows = []
    for question, lang in QUESTIONS:
        out = ask(client, args.base, question, lang)
        d = out["done"]
        rows.append(
            {
                "question": question,
                "lang": lang,
                "first_word_ms": out["first_word_ms"],
                "total_ms": out["total_ms"],
                "status": d["status"],
                "refused": d["refused"],
                "sources": [s["id"] for s in d["sources"]],
                "demos": [a["slug"] for a in d["actions"]],
                "interaction_id": d["interaction_id"],
                "answer": d["answer"],
            }
        )
        print(f"{out['first_word_ms']:>5} ms {out['total_ms']:>5} ms {d['status']:<7} {lang} {question[:60]}")
        time.sleep(args.pace)
    rss_end = rss_mb(port)

    db = sqlite3.connect(ROOT / "data" / "assistant.sqlite")
    db.row_factory = sqlite3.Row
    for row in rows:
        rec = db.execute(
            "SELECT cost_eur, tokens_in, tokens_out, embed_tokens, model, cached FROM interactions WHERE id = ?",
            (row["interaction_id"],),
        ).fetchone()
        row.update(dict(rec) if rec else {})

    generated = [r for r in rows if r["status"] == "ok" and not r.get("cached") and r.get("tokens_out")]
    summary = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "index_version": health.get("index_version"),
        "chat_model": health.get("chat_model"),
        "questions": len(rows),
        "generated": len(generated),
        "first_word_p50_ms": pct([r["first_word_ms"] for r in generated], 0.5),
        "first_word_p95_ms": pct([r["first_word_ms"] for r in generated], 0.95),
        "total_p50_ms": pct([r["total_ms"] for r in generated], 0.5),
        "total_p95_ms": pct([r["total_ms"] for r in generated], 0.95),
        "cached_total_ms": [r["total_ms"] for r in rows if r.get("cached")],
        "cost_per_generated_answer_eur": round(statistics.mean(r["cost_eur"] for r in generated), 7)
        if generated
        else None,
        "cost_per_question_eur_all": round(statistics.mean(r.get("cost_eur") or 0 for r in rows), 7),
        "tokens_in_mean": round(statistics.mean(r["tokens_in"] for r in generated)) if generated else None,
        "tokens_out_mean": round(statistics.mean(r["tokens_out"] for r in generated)) if generated else None,
        "server_rss_mb_start": rss_start,
        "server_rss_mb_end": rss_end,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out = Path(args.out) if args.out else ROOT / "docs" / f"measure-{datetime.now(UTC):%Y%m%d}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
