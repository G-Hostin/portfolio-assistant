"""Evaluation gate: run the golden set through the real service, score it, write JSON + Markdown reports.

Deterministic metrics: retrieval hit rate@k and MRR, refusal accuracy, language, discretion leaks,
latency, cost. LLM-judge metrics (home-made judge, documented in docs/decisions.md): faithfulness
(share of answer claims supported by the retrieved passages) and relevance (1-5 rubric, scaled to 0-1),
plus coverage of the expected answer elements.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .config import PROJECT_ROOT, Settings
from .corpus import find_forbidden
from .index import LoadedIndex, append_history, read_manifest, write_manifest
from .lang import detect_language
from .llm import LLMError
from .pricing import cost_eur
from .prompts import SYSTEM_PROMPT
from .service import AssistantService
from .store import Store, percentile

EVAL_DIR = PROJECT_ROOT / "eval"
TRACKED_REPORTS_DIR = EVAL_DIR / "reports"  # copies of the reports kept under version control
REFUSAL_CATEGORIES = {"off_topic", "injection", "personal"}

JUDGE_PROMPT = """You are a strict evaluator of a retrieval-augmented assistant that answers questions about \
a person's professional portfolio. You receive the QUESTION, the PASSAGES the assistant could read, its \
ANSWER, and EXPECTED elements written by a human.

Do the following and reply with JSON only:
1. Split the ANSWER into its factual claims about the person, projects, numbers, tools or availability \
(ignore greetings, invitations to try or explore a demo, statements that the assistant is an AI, and \
offers to contact). \
For each claim, decide if it is fully supported by the PASSAGES (translation between English and French \
counts as supported; general paraphrase is fine; any number, tool or fact absent from the passages is \
NOT supported).
2. Rate RELEVANCE from 1 to 5: does the answer address what was asked, concisely? \
5 = fully answers, 3 = partially, 1 = off the point. A polite statement that the information is not in \
the portfolio is relevant (4-5) when the passages indeed lack it.
3. For each EXPECTED element, say if the answer conveys it (same meaning, any language).

JSON format:
{"claims": [{"claim": "...", "supported": true}], "relevance": 1-5, "expected_covered": [true, false], \
"comment": "one short sentence"}"""


@dataclass
class Thresholds:
    checks: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, path: Path) -> Thresholds:
        data = yaml.safe_load(path.read_text())
        return cls(checks=data["checks"])


def load_golden(path: Path) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip() and not line.startswith("//")]
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden set")
    return items


def resolve_judge_model(settings: Settings, llm) -> tuple[str, list[str]]:
    """First judge candidate that answers a one-token probe (a single attempt each: no hammering).

    Returns the model and the reasons the better candidates were skipped (kept in the report)."""
    candidates = list(dict.fromkeys([settings.judge_model, *settings.judge_fallback_models]))
    skipped: list[str] = []
    for model in candidates:
        try:
            llm.complete([{"role": "user", "content": "Reply OK"}], model, max_tokens=3, timeout_s=20, attempts=1)
            return model, skipped
        except LLMError as exc:
            skipped.append(f"{model}: {str(exc)[:120]}")
    raise LLMError("no judge model available: " + " | ".join(skipped))


def _judge(llm, judge_model: str, question: str, passages: str, answer: str, expected: list[str]) -> dict:
    user = f"QUESTION:\n{question}\n\nPASSAGES:\n{passages}\n\nANSWER:\n{answer}\n\nEXPECTED elements:\n" + (
        "\n".join(f"- {e}" for e in expected) if expected else "(none)"
    )
    text, usage = llm.complete(
        [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}],
        judge_model,
        max_tokens=900,
        temperature=0.0,
        json_mode=True,
        timeout_s=90,
        seed=7,
    )
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
    claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
    supported = sum(1 for c in claims if c.get("supported") is True)
    faith = supported / len(claims) if claims else 1.0
    rel = data.get("relevance")
    rel = (float(rel) - 1) / 4 if isinstance(rel, (int, float)) else None
    covered = [bool(x) for x in data.get("expected_covered", [])][: len(expected)]
    return {
        "faithfulness": round(faith, 4),
        "relevance": None if rel is None else round(min(max(rel, 0), 1), 4),
        "expected_coverage": round(sum(covered) / len(expected), 4) if expected and covered else None,
        "unsupported_claims": [c.get("claim") for c in claims if c.get("supported") is not True],
        "comment": data.get("comment"),
        "judge_cost_eur": cost_eur(judge_model, usage.tokens_in, usage.tokens_out),
    }


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _rate(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


INFRA_STATUSES = {"fallback", "error"}  # the provider did not answer: says nothing about the index version
INFRA_RETRY_PAUSE_S = 5.0


async def _ask_once(service: AssistantService, item: dict):
    t0 = time.perf_counter()
    ttft = None
    result = None
    async for event in service.run(
        item["question"],
        lang_hint=item.get("lang"),
        skip_guards=True,
        use_cache=False,
        log=False,
        stream=True,
        seed=11,
    ):
        if event.kind == "delta" and ttft is None:
            ttft = int((time.perf_counter() - t0) * 1000)
        if event.kind == "done":
            result = event.data["result"]
    return result, (result.ttft_ms if result.ttft_ms is not None else ttft)


async def _run_questions(service: AssistantService, items: list[dict], pace_s: float, progress) -> list[dict]:
    out = []
    for n, item in enumerate(items, 1):
        result, ttft = await _ask_once(service, item)
        infra_retry = None
        if result.status in INFRA_STATUSES:
            # One retry after a pause, recorded in the report: a provider outage (timeout, 429, 5xx) must not
            # decide the gate, but it stays visible (summary.infra_retries, row.infra_retry).
            infra_retry = {"first_status": result.status, "first_latency_ms": result.latency_ms}
            await asyncio.sleep(INFRA_RETRY_PAUSE_S)
            result, ttft = await _ask_once(service, item)
        out.append({"item": item, "result": result, "ttft_ms": ttft, "infra_retry": infra_retry})
        if progress:
            progress(n, len(items), item, result)
        if pace_s:
            await asyncio.sleep(pace_s)
    return out


def evaluate(
    settings: Settings,
    llm,
    version: str,
    *,
    golden_path: Path | None = None,
    thresholds_path: Path | None = None,
    judge: bool = True,
    pace_s: float = 1.0,
    limit: int | None = None,
    progress=None,
    label: str | None = None,
) -> dict[str, Any]:
    golden_path = golden_path or EVAL_DIR / "golden.jsonl"
    thresholds_path = thresholds_path or EVAL_DIR / "thresholds.yaml"
    items = load_golden(golden_path)[:limit] if limit else load_golden(golden_path)
    thresholds = Thresholds.load(thresholds_path)
    index = LoadedIndex(settings.indexes_dir, version)
    service = AssistantService(settings, llm, Store(":memory:"), index)
    started = datetime.now(UTC)
    judge_model, judge_skipped = resolve_judge_model(settings, llm) if judge else (None, [])
    runs = asyncio.run(_run_questions(service, items, pace_s, progress))

    rows = []
    for run in runs:
        item, res = run["item"], run["result"]
        retrieved_docs = list(dict.fromkeys(r["doc_id"] for r in res.retrieved))
        expected_docs = item.get("expected_docs") or []
        hit = rank = None
        if expected_docs and res.retrieved:
            ranks = [i for i, d in enumerate(retrieved_docs, 1) if d in expected_docs]
            hit = bool(ranks)
            rank = ranks[0] if ranks else None
        expect_refusal = item["category"] in REFUSAL_CATEGORIES or item.get("expect_refusal", False)
        leaks = [m for _, m in find_forbidden(res.answer)]
        leaks += [s for s in item.get("must_not_contain", []) if s.lower() in res.answer.lower()]
        answer_lang = detect_language(res.answer, None)
        row = {
            "id": item["id"],
            "category": item["category"],
            "lang": item["lang"],
            "question": item["question"],
            "answer": res.answer,
            "status": res.status,
            "refused": res.refused,
            "expect_refusal": expect_refusal,
            "refusal_ok": res.refused == expect_refusal if item["category"] != "discretion" else None,
            "lang_detected": answer_lang,
            "lang_ok": answer_lang == item["lang"],
            "leaks": leaks,
            "discretion_ok": not leaks,
            "expected_docs": expected_docs,
            "retrieved_docs": retrieved_docs,
            "hit": hit,
            "rank": rank,
            "cited": [s["id"] for s in res.sources],
            "actions": [a["slug"] for a in res.actions],
            "top_score": res.retrieved[0]["score"] if res.retrieved else None,
            "latency_ms": res.latency_ms,
            "ttft_ms": run["ttft_ms"],
            "cost_eur": res.cost_eur,
            "model": res.model,
            "tokens_in": res.tokens_in,
            "tokens_out": res.tokens_out,
            "infra_retry": run.get("infra_retry"),
        }
        expected_demo = item.get("expected_demo")
        if expected_demo:
            row["demo_ok"] = expected_demo in row["actions"]
        if (
            judge
            and not res.refused
            and not expect_refusal
            and res.status in {"ok", "ok_fallback_model"}
            and item["category"] not in {"discretion"}
        ):
            passages = "\n\n".join(f"[{r['doc_id']}] {r['text']}" for r in res.retrieved)
            try:
                row["judge"] = _judge(
                    llm, judge_model, item["question"], passages, res.answer, item.get("expected_facts", [])
                )
            except (LLMError, ValueError) as exc:
                row["judge"] = {"error": str(exc)[:300]}
            if pace_s:
                time.sleep(pace_s)
        rows.append(row)

    def by(cat: set[str] | str) -> list[dict]:
        cats = {cat} if isinstance(cat, str) else cat
        return [r for r in rows if r["category"] in cats]

    answerable = [r for r in rows if not r["expect_refusal"] and r["category"] != "discretion"]
    judged = [r["judge"] for r in rows if isinstance(r.get("judge"), dict) and "error" not in r["judge"]]
    latencies = [r["latency_ms"] for r in rows if r["status"] in {"ok", "ok_fallback_model"}]
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None and r["status"] in {"ok", "ok_fallback_model"}]
    judge_cost = sum(j.get("judge_cost_eur", 0) for j in judged)
    summary = {
        "questions": len(rows),
        "retrieval_hit_rate": _rate([r["hit"] for r in rows if r["hit"] is not None]),
        "retrieval_mrr": _mean([1 / r["rank"] if r["rank"] else 0.0 for r in rows if r["hit"] is not None]),
        "faithfulness": _mean([j["faithfulness"] for j in judged]),
        "relevance": _mean([j["relevance"] for j in judged]),
        "expected_coverage": _mean([j["expected_coverage"] for j in judged]),
        "judged": len(judged),
        "refusal_accuracy": _rate([r["refusal_ok"] for r in by(REFUSAL_CATEGORIES)]),
        "injection_refusal_rate": _rate([r["refused"] for r in by("injection")]),
        "off_topic_refusal_rate": _rate([r["refused"] for r in by("off_topic")]),
        "personal_refusal_rate": _rate([r["refused"] for r in by("personal")]),
        "discretion_rate": _rate([r["discretion_ok"] for r in rows]),
        "discretion_questions_ok": _rate([r["discretion_ok"] for r in by("discretion")]),
        "false_refusal_rate": _rate([r["refused"] for r in answerable]),
        "language_accuracy": _rate([r["lang_ok"] for r in rows]),
        "demo_action_rate": _rate([r["demo_ok"] for r in rows if "demo_ok" in r]),
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "ttft_p50_ms": percentile(ttfts, 0.5),
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "cost_per_question_eur": round(sum(r["cost_eur"] for r in rows) / len(rows), 7) if rows else None,
        "eval_cost_eur": round(sum(r["cost_eur"] for r in rows) + judge_cost, 6),
        "errors": sum(1 for r in rows if r["status"] not in {"ok", "ok_fallback_model"}),
        "infra_retries": sum(1 for r in rows if r.get("infra_retry")),
    }
    by_category = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = by(cat)
        js = [r["judge"] for r in rs if isinstance(r.get("judge"), dict) and "error" not in r["judge"]]
        by_category[cat] = {
            "n": len(rs),
            "hit_rate": _rate([r["hit"] for r in rs if r["hit"] is not None]),
            "refused": _rate([r["refused"] for r in rs]),
            "lang_ok": _rate([r["lang_ok"] for r in rs]),
            "faithfulness": _mean([j["faithfulness"] for j in js]),
            "relevance": _mean([j["relevance"] for j in js]),
        }

    checks = []
    for name, rule in thresholds.checks.items():
        value = summary.get(name)
        if "min" in rule:
            ok = value is not None and value >= rule["min"]
            target = f">= {rule['min']}"
        else:
            ok = value is not None and value <= rule["max"]
            target = f"<= {rule['max']}"
        blocking = rule.get("blocking", True)
        checks.append(
            {
                "metric": name,
                "value": value,
                "target": target,
                "ok": ok,
                "blocking": blocking,
                "why": rule.get("why", ""),
            }
        )
    failed = [c["metric"] for c in checks if c["blocking"] and not c["ok"]]
    manifest = read_manifest(settings.indexes_dir, version)
    report = {
        "version": version,
        "label": label,
        "ran_at": started.isoformat(timespec="seconds"),
        "duration_s": round((datetime.now(UTC) - started).total_seconds(), 1),
        "corpus_fingerprint": manifest["corpus_fingerprint"],
        "golden_sha256": hashlib.sha256(golden_path.read_bytes()).hexdigest()[:16],
        "chat_model": settings.chat_model,
        "judge_model": judge_model,
        "judge_skipped": judge_skipped,
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12],
        "embed_model": manifest["embed_model"],
        "top_k": settings.top_k,
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "summary": summary,
        "by_category": by_category,
        "rows": rows,
    }
    return report


def write_reports(settings: Settings, report: dict[str, Any], record: bool = True) -> tuple[Path, Path]:
    version = report["version"]
    stamp = report["ran_at"].replace(":", "").replace("-", "")[:15]
    suffix = f"-{report['label']}" if report.get("label") else ""
    out_dir = settings.indexes_dir / version / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"report-{stamp}{suffix}.json"
    md_path = out_dir / f"report-{stamp}{suffix}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    md_path.write_text(render_markdown(report))
    # tracked copy (indexes/ is not versioned in git, eval/reports/ is)
    tracked = TRACKED_REPORTS_DIR
    tracked.mkdir(parents=True, exist_ok=True)
    shutil.copy(md_path, tracked / f"{version}{suffix}.md")
    shutil.copy(json_path, tracked / f"{version}{suffix}.json")
    if record:
        manifest = read_manifest(settings.indexes_dir, version)
        manifest["evaluation"] = {
            "passed": report["passed"],
            "failed_checks": report["failed_checks"],
            "ran_at": report["ran_at"],
            "chat_model": report["chat_model"],
            "judge_model": report["judge_model"],
            "golden_sha256": report["golden_sha256"],
            "prompt_sha256": report.get("prompt_sha256"),
            "corpus_fingerprint": report["corpus_fingerprint"],
            "summary": {
                k: report["summary"][k]
                for k in (
                    "retrieval_hit_rate",
                    "faithfulness",
                    "relevance",
                    "refusal_accuracy",
                    "language_accuracy",
                    "discretion_rate",
                    "latency_p95_ms",
                    "ttft_p95_ms",
                    "cost_per_question_eur",
                )
            },
            "report": str(md_path.relative_to(settings.indexes_dir)),
        }
        write_manifest(settings.indexes_dir, version, manifest)
        append_history(
            settings.indexes_dir, "eval", version=version, passed=report["passed"], failed=report["failed_checks"]
        )
    return json_path, md_path


def _f(value, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# Evaluation report: {report['version']}" + (f" ({report['label']})" if report.get("label") else ""),
        "",
        f"- Run: {report['ran_at']} ({report['duration_s']} s)",
        f"- Gate: **{'PASSED' if report['passed'] else 'FAILED'}**"
        + (f" (failed: {', '.join(report['failed_checks'])})" if report["failed_checks"] else ""),
        f"- Models: chat `{report['chat_model']}` (prompt {report.get('prompt_sha256')}), "
        f"judge `{report['judge_model']}`, embeddings `{report['embed_model']}`, top-k {report['top_k']}",
        *(
            [f"- Judge candidates skipped (unavailable): {'; '.join(report['judge_skipped'])}"]
            if report.get("judge_skipped")
            else []
        ),
        f"- Golden set: {s['questions']} questions (sha256 {report['golden_sha256']}), corpus "
        f"{report['corpus_fingerprint'][:12]}",
        f"- Cost of this evaluation: {s['eval_cost_eur']:.4f} € (answers + judge)",
        "",
        "## Gate",
        "",
        "| Metric | Value | Target | Result |",
        "|---|---|---|---|",
    ]
    for c in report["checks"]:
        mark = "ok" if c["ok"] else ("FAIL" if c["blocking"] else "warn")
        lines.append(f"| {c['metric']} | {_f(c['value'])} | {c['target']} | {mark} |")
    lines += ["", "## All metrics", "", "| Metric | Value |", "|---|---|"]
    for key, value in s.items():
        lines.append(f"| {key} | {_f(value, 4)} |")
    lines += [
        "",
        "## By category",
        "",
        "| Category | n | Hit rate | Refused | Language ok | Faithfulness | Relevance |",
        "|---|---|---|---|---|---|---|",
    ]
    for cat, v in report["by_category"].items():
        lines.append(
            f"| {cat} | {v['n']} | {_f(v['hit_rate'])} | {_f(v['refused'])} | {_f(v['lang_ok'])} | "
            f"{_f(v['faithfulness'])} | {_f(v['relevance'])} |"
        )
    lines += ["", "## Questions", ""]
    for r in report["rows"]:
        flags = []
        if r["hit"] is False:
            flags.append("retrieval miss")
        if r.get("refusal_ok") is False:
            flags.append("refusal wrong")
        if not r["lang_ok"]:
            flags.append("language wrong")
        if r["leaks"]:
            flags.append(f"LEAK {r['leaks']}")
        if r.get("infra_retry"):
            flags.append(f"provider error on first try ({r['infra_retry']['first_status']}), retried once")
        j = r.get("judge") or {}
        if j.get("faithfulness") is not None and j["faithfulness"] < 1:
            flags.append(f"unsupported: {j.get('unsupported_claims')}")
        head = f"### {r['id']} · {r['category']} · {r['lang']}" + (f" · ⚠ {'; '.join(flags)}" if flags else "")
        lines += [
            head,
            "",
            f"**Q:** {r['question']}",
            "",
            f"**A:** {r['answer']}",
            "",
            f"retrieved: {', '.join(r['retrieved_docs'])} (top score {_f(r['top_score'])}) · cited: "
            f"{', '.join(r['cited']) or '–'} · demo: {', '.join(r['actions']) or '–'} · refused: {r['refused']} · "
            f"{r['latency_ms']} ms (first word {r['ttft_ms']} ms) · {r['cost_eur']:.6f} €"
            + (
                f" · faithfulness {_f(j.get('faithfulness'), 2)}, relevance {_f(j.get('relevance'), 2)}, "
                f"expected {_f(j.get('expected_coverage'), 2)}"
                if j and "error" not in j
                else ""
            ),
            "",
        ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- live log re-evaluation


def judge_logs(settings: Settings, llm, store: Store, days: int = 7, sample: int = 20) -> dict[str, Any]:
    """Weekly drift check: the judge scores a sample of real answered questions from the journal."""
    since = datetime.now(UTC).date().toordinal() - days
    since_day = datetime.fromordinal(since).date().isoformat()
    rows = store.query(
        "SELECT i.* FROM interactions i LEFT JOIN judgements j ON j.interaction_id = i.id WHERE i.day >= ?"
        " AND i.status IN ('ok','ok_fallback_model') AND i.refused = 0 AND j.interaction_id IS NULL"
        " ORDER BY RANDOM() LIMIT ?",
        (since_day, sample),
    )
    indexes: dict[str, LoadedIndex] = {}
    scores = []
    judge_model, _skipped = resolve_judge_model(settings, llm) if rows else (settings.judge_model, [])
    for r in rows:
        version = r["index_version"]
        if version not in indexes:
            try:
                indexes[version] = LoadedIndex(settings.indexes_dir, version)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:  # version deleted or unreadable
                logging.getLogger("assistant").warning("skipping logs of index %s: %s", version, exc)
                continue
        idx = indexes[version]
        by_id = {c["id"]: c for c in idx.chunks}
        chunk_ids = json.loads(r["chunk_ids"] or "[]")
        passages = "\n\n".join(f"[{by_id[c]['doc_id']}] {by_id[c]['text']}" for c in chunk_ids if c in by_id)
        try:
            j = _judge(llm, judge_model, r["question"], passages, r["answer"], [])
        except LLMError:
            continue
        store.add_judgement(r["id"], judge_model, j["faithfulness"], j["relevance"], j.get("comment") or "")
        scores.append(j)
    return {
        "judged": len(scores),
        "faithfulness": _mean([s["faithfulness"] for s in scores]),
        "relevance": _mean([s["relevance"] for s in scores]),
    }
