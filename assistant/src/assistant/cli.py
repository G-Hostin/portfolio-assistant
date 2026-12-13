"""Command line: `uv run assistant <command>`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from .config import PROJECT_ROOT, get_settings

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Portfolio Assistant: build, evaluate, promote and serve the RAG index.",
)


def _resolve(version: str) -> str:
    from .index import active_version, list_versions

    settings = get_settings()
    versions = list_versions(settings.indexes_dir)
    if version == "latest":
        if not versions:
            raise typer.BadParameter("no index version yet: run `assistant build`")
        return versions[-1]
    if version == "active":
        active = active_version(settings.indexes_dir)
        if not active:
            raise typer.BadParameter("no active version")
        return active
    matches = [v for v in versions if v == version or v.startswith(version)]
    if len(matches) != 1:
        raise typer.BadParameter(f"unknown or ambiguous version '{version}'")
    return matches[0]


def _corpus_path(corpus: Path | None) -> Path:
    return (corpus or get_settings().corpus_dir).expanduser().resolve()


@app.command()
def validate(
    corpus: Path | None = typer.Option(None, help="Corpus folder (default: ../content)"),
    strict: bool = typer.Option(False, help="Fail on warnings too"),
) -> None:
    """Validate the corpus: YAML schema, discretion terms, internal links."""
    from .corpus import chunk_corpus, load_corpus

    path = _corpus_path(corpus)
    c = load_corpus(path)
    for issue in c.issues:
        typer.echo(str(issue))
    chunks = chunk_corpus(c) if not c.errors else []
    typer.echo(
        f"\n{path}: {len(c.documents)} documents, {len(chunks)} passages, "
        f"{len(c.errors)} error(s), {len(c.warnings)} warning(s), fingerprint {c.fingerprint[:12]}"
    )
    if c.errors or (strict and c.warnings):
        raise typer.Exit(1)


@app.command()
def build(
    corpus: Path | None = typer.Option(None, help="Corpus folder (default: ../content)"),
    note: str | None = typer.Option(None, help="Free note stored in the manifest"),
) -> None:
    """Validate, chunk, embed (cached by passage fingerprint) and write a new immutable index version."""
    from .corpus import load_corpus
    from .index import EmbeddingCache, build_index
    from .llm import make_llm

    settings = get_settings()
    path = _corpus_path(corpus)
    c = load_corpus(path)
    if c.errors:
        for issue in c.errors:
            typer.echo(str(issue), err=True)
        typer.echo(f"corpus invalid: {len(c.errors)} error(s)", err=True)
        raise typer.Exit(1)
    cache = EmbeddingCache(settings.embed_cache_path)
    try:
        res = build_index(c, settings.indexes_dir, cache, make_llm(settings), settings.embed_model, note=note)
    finally:
        cache.close()
    m = res.manifest
    if res.reused:
        typer.echo(f"corpus unchanged: existing version {res.version} reused (nothing paid)")
    else:
        typer.echo(
            f"built {res.version}: {m['documents']} documents, {m['chunks']} passages, "
            f"{m['embedded_now']} embedded now, {m['reused_from_cache']} from cache, "
            f"{m['embedding_tokens_paid']} tokens, {m['build_cost_eur']:.6f} €"
        )
    typer.echo(res.version)


@app.command("eval")
def eval_cmd(
    version: str = typer.Argument("latest", help="Version name, prefix, 'latest' or 'active'"),
    judge: bool = typer.Option(True, help="Use the LLM judge (faithfulness, relevance)"),
    limit: int | None = typer.Option(None, help="Only the first N questions (smoke test)"),
    pace: float = typer.Option(1.0, help="Seconds between API calls (rate limits)"),
    label: str | None = typer.Option(None, help="Suffix for the report file (experiments)"),
    record: bool = typer.Option(True, help="Store the result in the manifest (gate)"),
) -> None:
    """Run the golden set against a version and write JSON + Markdown reports."""
    from .evaluate import evaluate, write_reports
    from .llm import make_llm

    settings = get_settings()
    v = _resolve(version)

    def progress(n, total, item, result):
        mark = "refused" if result.refused else "answered"
        typer.echo(f"  [{n:>2}/{total}] {item['id']:<28} {mark:<8} {result.latency_ms:>5} ms")

    report = evaluate(
        settings, make_llm(settings), v, judge=judge, pace_s=pace, limit=limit, progress=progress, label=label
    )
    _json_path, md_path = write_reports(settings, report, record=record and limit is None)
    s = report["summary"]
    typer.echo(
        json.dumps(
            {
                k: s[k]
                for k in (
                    "retrieval_hit_rate",
                    "retrieval_mrr",
                    "faithfulness",
                    "relevance",
                    "expected_coverage",
                    "refusal_accuracy",
                    "false_refusal_rate",
                    "discretion_rate",
                    "language_accuracy",
                    "demo_action_rate",
                    "latency_p50_ms",
                    "latency_p95_ms",
                    "ttft_p95_ms",
                    "cost_per_question_eur",
                    "eval_cost_eur",
                    "errors",
                )
            },
            indent=2,
        )
    )
    typer.echo(f"gate: {'PASSED' if report['passed'] else 'FAILED ' + str(report['failed_checks'])}")
    typer.echo(f"report: {md_path}")
    if not report["passed"]:
        raise typer.Exit(2)


@app.command()
def promote(
    version: str = typer.Argument("latest"), force: bool = typer.Option(False, help="Skip the gate (logged in history)")
) -> None:
    """Put a version in service. Refused if its evaluation failed or is missing."""
    from .index import PromotionError
    from .index import promote as do_promote

    settings = get_settings()
    v = _resolve(version)
    try:
        previous = do_promote(settings.indexes_dir, v, force=force)
    except PromotionError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"active: {v} (previous: {previous})")


@app.command()
def rollback(to: str | None = typer.Option(None, help="Target version (default: previous in service)")) -> None:
    """Go back to the previous version in service."""
    from .index import PromotionError
    from .index import rollback as do_rollback

    settings = get_settings()
    try:
        current, target = do_rollback(settings.indexes_dir, _resolve(to) if to else None)
    except PromotionError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"rolled back: {current} -> {target}")


@app.command()
def versions() -> None:
    """List index versions with their gate result."""
    from .index import active_version, list_versions, read_manifest

    settings = get_settings()
    active = active_version(settings.indexes_dir)
    for v in list_versions(settings.indexes_dir):
        m = read_manifest(settings.indexes_dir, v)
        ev = m.get("evaluation") or {}
        gate = {True: "pass", False: "FAIL"}.get(ev.get("passed"), "not evaluated")
        s = ev.get("summary") or {}
        typer.echo(
            f"{'*' if v == active else ' '} {v}  chunks={m['chunks']:<4} gate={gate:<13} "
            f"hit={s.get('retrieval_hit_rate')} faith={s.get('faithfulness')} "
            f"rel={s.get('relevance')} corpus={Path(m['corpus_dir']).name}"
        )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8100), reload: bool = typer.Option(False)
) -> None:
    """Run the API (uvicorn)."""
    import uvicorn

    uvicorn.run(
        "assistant.asgi:app",
        host=host,
        port=port,
        reload=reload,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="info",
    )


@app.command()
def purge(days: int | None = typer.Option(None, help="Retention in days (default: RETENTION_DAYS=90)")) -> None:
    """Delete journal rows older than the retention period (GDPR)."""
    from .store import Store

    settings = get_settings()
    store = Store(settings.db_path)
    out = store.purge(days if days is not None else settings.retention_days)
    typer.echo(json.dumps(out))


@app.command("judge-logs")
def judge_logs_cmd(days: int = typer.Option(7), sample: int = typer.Option(20)) -> None:
    """Weekly drift check: the LLM judge scores a sample of real answers from the journal."""
    from .evaluate import judge_logs
    from .llm import make_llm
    from .store import Store

    settings = get_settings()
    out = judge_logs(settings, make_llm(settings), Store(settings.db_path), days=days, sample=sample)
    typer.echo(json.dumps(out))


@app.command()
def ask(question: str, lang: str | None = typer.Option(None)) -> None:
    """Ask one question to the active index from the terminal (not logged)."""
    import asyncio

    from .index import LoadedIndex, active_version
    from .llm import make_llm
    from .service import AssistantService
    from .store import Store

    settings = get_settings()
    version = active_version(settings.indexes_dir)
    if not version:
        typer.echo("no active version", err=True)
        raise typer.Exit(1)
    svc = AssistantService(settings, make_llm(settings), Store(":memory:"), LoadedIndex(settings.indexes_dir, version))

    async def run():
        async for ev in svc.run(question, lang_hint=lang, skip_guards=True, log=False, stream=True):
            if ev.kind == "delta":
                sys.stdout.write(ev.data["text"])
                sys.stdout.flush()
            elif ev.kind == "replace":
                sys.stdout.write("\n[corrected] " + ev.data["text"])
            elif ev.kind == "done":
                r = ev.data["result"]
                typer.echo(
                    f"\n\nsources: {[s['id'] for s in r.sources]} actions: {[a['slug'] for a in r.actions]}"
                    f" refused={r.refused} {r.latency_ms} ms {r.cost_eur:.6f} €"
                )

    asyncio.run(run())


@app.command()
def info() -> None:
    """Show the effective configuration (secrets masked)."""
    s = get_settings()
    typer.echo(
        json.dumps(
            {
                "project_root": str(PROJECT_ROOT),
                "corpus_dir": str(s.corpus_dir),
                "indexes_dir": str(s.indexes_dir),
                "data_dir": str(s.data_dir),
                "embed_model": s.embed_model,
                "chat_model": s.chat_model,
                "chat_fallback_model": s.chat_fallback_model,
                "judge_model": s.judge_model,
                "top_k": s.top_k,
                "daily_budget_eur": s.daily_budget_eur,
                "rate_per_minute": s.rate_per_minute,
                "rate_per_day": s.rate_per_day,
                "cors_origins": s.cors_origins,
                "mistral_api_key": "set" if s.mistral_api_key else "missing",
                "admin_token": "set" if s.admin_token else "missing",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
