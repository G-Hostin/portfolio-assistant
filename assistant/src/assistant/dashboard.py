"""Server-rendered admin dashboard (no JavaScript framework, no external asset)."""

from __future__ import annotations

import html
from datetime import UTC, datetime, timedelta

from .index import list_versions, read_history, read_manifest
from .store import corpus_gaps, daily_series, recent_feedback, top_questions, window_stats


def _fmt(value, suffix: str = "", digits: int = 0) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        value = round(value, digits) if digits else round(value)
    return f"{value}{suffix}"


def _pct(value) -> str:
    return "–" if value is None else f"{value * 100:.0f} %"


def _table(headers: list[str], rows: list[list], empty: str = "Nothing yet.") -> str:
    if not rows:
        return f"<p class='muted'>{html.escape(empty)}</p>"
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _bars(series: list[dict], key: str, label: str, fmt=lambda v: str(v)) -> str:
    if not series:
        return ""
    peak = max((s.get(key) or 0) for s in series) or 1
    items = "".join(
        f"<div class='bar' title='{s['day']}: {fmt(s.get(key) or 0)}'>"
        f"<span style='height:{max(2, int(100 * (s.get(key) or 0) / peak))}%'></span><em>{s['day'][5:]}</em></div>"
        for s in series
    )
    return f"<h3>{html.escape(label)}</h3><div class='bars'>{items}</div>"


def render_admin(store, service, settings) -> str:
    now = datetime.now(UTC)
    today = now.date().isoformat()
    week = (now - timedelta(days=6)).date().isoformat()
    month = (now - timedelta(days=29)).date().isoformat()
    prev_week_start = (now - timedelta(days=13)).date().isoformat()
    prev_week_end = (now - timedelta(days=7)).date().isoformat()
    thr = settings.low_score_threshold
    s_today = window_stats(store, today, low_score_threshold=thr)
    s_week = window_stats(store, week, low_score_threshold=thr)
    s_prev = window_stats(store, prev_week_start, prev_week_end, low_score_threshold=thr)
    s_month = window_stats(store, month, low_score_threshold=thr)
    series = daily_series(store, 30)

    def drift(key: str, higher_is_bad: bool = True) -> str:
        cur, prev = s_week.get(key), s_prev.get(key)
        if cur is None or prev is None:
            return ""
        delta = cur - prev
        bad = delta > 0.05 if higher_is_bad else delta < -0.05
        return f" <span class='{'bad' if bad else 'ok'}'>({'+' if delta >= 0 else ''}{delta * 100:.0f} pts vs previous week)</span>"

    cards = [
        ("Questions today / 7 d / 30 d", f"{s_today['questions']} / {s_week['questions']} / {s_month['questions']}"),
        (
            "Latency p50 / p95 (7 d)",
            f"{_fmt(s_week['latency_p50_ms'], ' ms')} / {_fmt(s_week['latency_p95_ms'], ' ms')}",
        ),
        (
            "Time to first word p50 / p95",
            f"{_fmt(s_week['ttft_p50_ms'], ' ms')} / {_fmt(s_week['ttft_p95_ms'], ' ms')}",
        ),
        ("Cost today / budget", f"{s_today['cost_eur']:.4f} € / {settings.daily_budget_eur:.2f} €"),
        (
            "Cost 30 d (per question)",
            f"{s_month['cost_eur']:.4f} € ({_fmt(s_month['cost_per_question_eur'], ' €', 5)})",
        ),
        (
            "👍 rate (7 d)",
            f"{_pct(s_week['thumbs_up_rate'])} of {s_week['feedback_count']} votes" + drift("thumbs_up_rate", False),
        ),
        ("Refusal rate (7 d)", _pct(s_week["refusal_rate"]) + drift("refusal_rate")),
        ("Weak retrieval (7 d)", _pct(s_week["low_retrieval_rate"]) + drift("low_retrieval_rate")),
        ("Demo offered (7 d)", _pct(s_week["demo_offer_rate"])),
        ("Fallbacks / budget blocks (7 d)", f"{_pct(s_week['fallback_rate'])} / {s_week['budget_blocked']}"),
    ]
    cards_html = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in cards)

    versions = []
    active = service.index.version if service.index else None
    for v in reversed(list_versions(settings.indexes_dir)):
        m = read_manifest(settings.indexes_dir, v)
        ev = m.get("evaluation") or {}
        summ = ev.get("summary") or {}
        versions.append(
            [
                ("● " if v == active else "") + v,
                m.get("created_at", ""),
                m.get("chunks"),
                m.get("embed_model"),
                f"{m.get('build_cost_eur', 0):.5f} €",
                {True: "pass", False: "FAIL"}.get(ev.get("passed"), "not evaluated"),
                _fmt(summ.get("retrieval_hit_rate"), "", 2),
                _fmt(summ.get("faithfulness"), "", 2),
                _fmt(summ.get("relevance"), "", 2),
                _fmt(summ.get("refusal_accuracy"), "", 2),
            ]
        )
    history = [
        [h["at"], h["event"], h.get("version", ""), h.get("previous") or ""]
        for h in reversed(read_history(settings.indexes_dir)[-15:])
    ]
    gaps = [
        [g["ts"][:16], g["lang"], g["question"][:120], g["top_score"], "yes" if g["refused"] else "no"]
        for g in corpus_gaps(store, month, thr)
    ]
    tops = [[t["n"], t["question"][:120]] for t in top_questions(store, month)]
    fbs = [
        [f["ts"][:16], "👍" if f["rating"] > 0 else "👎", (f["comment"] or "")[:80], f["question"][:80]]
        for f in recent_feedback(store)
    ]
    judged = store.query(
        "SELECT COUNT(*) AS n, AVG(faithfulness) AS f, AVG(relevance) AS r FROM judgements WHERE ts >= ?", (month,)
    )[0]

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">
<title>Portfolio Assistant · admin</title><style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1d2528;background:#f6f7f5}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 8px}} h3{{font-size:13px;margin:16px 0 6px;color:#455}}
.muted{{color:#6b7570}} .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px}}
.card{{background:#fff;border:1px solid #dde2de;border-radius:8px;padding:10px 12px}}
.k{{color:#5a6661;font-size:12px}} .v{{font-size:16px;font-weight:600;margin-top:2px}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px}}
th,td{{border-bottom:1px solid #e6e9e7;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#eef1ef}}
.bars{{display:flex;gap:3px;align-items:flex-end;height:110px;background:#fff;border:1px solid #dde2de;padding:8px;border-radius:8px}}
.bar{{flex:1;display:flex;flex-direction:column;justify-content:flex-end;height:100%;align-items:center}}
.bar span{{display:block;width:100%;background:#0f766e;border-radius:2px 2px 0 0}} .bar em{{font-size:9px;color:#889;font-style:normal}}
.bad{{color:#b42318}} .ok{{color:#0f766e}}
</style></head><body>
<h1>Portfolio Assistant · monitoring</h1>
<p class="muted">Active index: <b>{html.escape(str(active))}</b> · chat model {html.escape(settings.chat_model)} ·
generated {now.isoformat(timespec="seconds")} · weak retrieval = best passage score &lt; {thr}</p>
<div class="grid">{cards_html}</div>
{_bars(series, "questions", "Questions per day (30 days)")}
{_bars(series, "cost_eur", "Cost per day (EUR)", lambda v: f"{v:.4f} €")}
{_bars(series, "latency_p95_ms", "Latency p95 per day (ms)", lambda v: f"{v:.0f} ms")}
<h2>Corpus gaps: questions with weak retrieval (30 days)</h2>
<p class="muted">Candidates for new content in <code>content/</code>, or for new refusal examples in the golden set.</p>
{_table(["When", "Lang", "Question", "Top score", "Refused"], gaps, "No weak-retrieval question.")}
<h2>Most frequent questions (30 days)</h2>
{_table(["Count", "Question"], tops)}
<h2>Latest feedback</h2>
{_table(["When", "Vote", "Comment", "Question"], fbs, "No feedback yet.")}
<h2>Weekly re-evaluation of real questions (LLM judge, 30 days)</h2>
<p>{judged["n"]} judged · faithfulness {_fmt(judged["f"], "", 2)} · relevance {_fmt(judged["r"], "", 2)}
<span class="muted">(run <code>assistant judge-logs</code>)</span></p>
<h2>Index versions</h2>
{_table(["Version", "Built", "Chunks", "Embedding", "Build cost", "Gate", "Hit@k", "Faithful.", "Relevance", "Refusals"], versions)}
<h2>Service history</h2>
{_table(["When", "Event", "Version", "Previous"], history)}
</body></html>"""
