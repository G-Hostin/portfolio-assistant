"""FastAPI application: /v1/ask (JSON + SSE), /v1/feedback, /v1/health, /v1/stats, /metrics, /admin."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from . import metrics
from .config import PROJECT_ROOT, Settings, get_settings
from .dashboard import render_admin
from .llm import LLM, make_llm
from .service import AssistantService, GuardError
from .store import Store, window_stats

log = logging.getLogger("assistant")
PURGE_EVERY_S = 6 * 3600


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Visitor question (the service rejects more than 500 characters)",
    )
    lang: Literal["en", "fr"] | None = Field(None, description="Site language, used when detection is unsure")
    session_id: str | None = Field(None, max_length=64)


class Source(BaseModel):
    id: str
    title: str
    url: str
    type: str


class Action(BaseModel):
    type: Literal["open_demo"]
    slug: str
    label: str
    url: str | None = None


class AskResponse(BaseModel):
    interaction_id: str
    answer: str
    sources: list[Source]
    actions: list[Action]
    index_version: str | None
    latency_ms: int
    lang: str
    refused: bool
    status: str


class FeedbackRequest(BaseModel):
    interaction_id: str = Field(..., min_length=8, max_length=64)
    rating: Literal[1, -1]
    comment: str | None = Field(None, max_length=1000)


def client_ip(request: Request, settings: Settings) -> str | None:
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else None


def create_app(settings: Settings | None = None, llm: LLM | None = None, store: Store | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.store = store or Store(settings.db_path)
        app.state.service = AssistantService(settings, llm or make_llm(settings), app.state.store)
        try:
            version = app.state.service.load_active()
            log.info("active index: %s", version)
        except Exception as exc:  # noqa: BLE001 - serve the fallback message rather than crash
            log.error("could not load the active index: %s", exc)
        app.state.store.purge(settings.retention_days)
        app.state.purge_task = asyncio.create_task(_purge_loop(app))
        yield
        app.state.purge_task.cancel()

    async def _purge_loop(app: FastAPI) -> None:
        while True:
            await asyncio.sleep(PURGE_EVERY_S)
            try:
                app.state.store.purge(settings.retention_days)
                app.state.service.load_active()  # pick up a promotion / rollback without restart
            except Exception as exc:  # noqa: BLE001
                log.error("maintenance failed: %s", exc)

    app = FastAPI(
        title="Portfolio Assistant API",
        description="RAG assistant over Gregory Hostin's portfolio (P15). Answers are AI-generated.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
        max_age=600,
    )

    def service(request: Request) -> AssistantService:
        return request.app.state.service

    @app.exception_handler(GuardError)
    async def guard_handler(request: Request, exc: GuardError):
        headers = {"Retry-After": "60"} if exc.status == 429 else None
        return JSONResponse(status_code=exc.status, content={"error": exc.code, "detail": exc.message}, headers=headers)

    # ------------------------------------------------------------------ ask
    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request, svc: AssistantService = Depends(service)):
        ip = client_ip(request, settings)
        result = await svc.ask(body.question, lang_hint=body.lang, ip=ip, session_id=body.session_id)
        return result.public()

    @app.post("/v1/ask/stream")
    async def ask_stream(body: AskRequest, request: Request, svc: AssistantService = Depends(service)):
        ip = client_ip(request, settings)
        gen = svc.run(body.question, lang_hint=body.lang, ip=ip, session_id=body.session_id, stream=True)
        first = await gen.__anext__()  # raises GuardError before the stream starts (proper HTTP status)

        async def events():
            yield _sse("meta", first.data)
            try:
                async for event in gen:
                    if event.kind == "done":
                        yield _sse("done", event.data["result"].public())
                    else:
                        yield _sse(event.kind, event.data)
            except Exception:
                log.exception("stream failed")  # details stay in the server log, never sent to the visitor
                yield _sse("error", {"detail": "internal error"})

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    # ------------------------------------------------------------------ feedback
    @app.post("/v1/feedback")
    async def feedback(body: FeedbackRequest, request: Request):
        ok = request.app.state.store.add_feedback(body.interaction_id, body.rating, body.comment)
        if not ok:
            raise HTTPException(status_code=404, detail="unknown interaction_id")
        metrics.FEEDBACK.labels(rating="up" if body.rating > 0 else "down").inc()
        return {"status": "ok"}

    # ------------------------------------------------------------------ health / stats / metrics
    @app.get("/v1/health")
    async def health(request: Request):
        svc: AssistantService = request.app.state.service
        svc.maybe_reload()  # a promotion or rollback is visible here within seconds
        idx = svc.index
        ok = idx is not None
        return JSONResponse(
            status_code=200 if ok else 503,
            content={
                "status": "ok" if ok else "degraded",
                "index_version": idx.version if idx else None,
                "chunks": len(idx.chunks) if idx else 0,
                "embed_model": idx.embed_model if idx else None,
                "chat_model": settings.chat_model,
                "llm_configured": bool(settings.mistral_api_key),
                "time": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )

    @app.get("/v1/stats")
    async def stats(request: Request):
        """Public aggregates (no question text, no identifiers)."""
        store_: Store = request.app.state.store
        since = (datetime.now(UTC) - timedelta(days=29)).date().isoformat()
        s = window_stats(store_, since, low_score_threshold=settings.low_score_threshold)
        svc: AssistantService = request.app.state.service
        return {
            "window_days": 30,
            "questions": s["questions"],
            "latency_p50_ms": s["latency_p50_ms"],
            "latency_p95_ms": s["latency_p95_ms"],
            "thumbs_up_rate": s["thumbs_up_rate"],
            "refusal_rate": s["refusal_rate"],
            "index_version": svc.index.version if svc.index else None,
            "evaluation": (svc.index.manifest.get("evaluation") or {}).get("summary") if svc.index else None,
        }

    @app.get("/metrics")
    async def prom(request: Request):
        today = datetime.now(UTC).date().isoformat()
        spent = request.app.state.store.cost_for_day(today)
        metrics.BUDGET_LEFT.set(max(0.0, settings.daily_budget_eur - spent))
        return Response(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    # ------------------------------------------------------------------ admin dashboard
    def require_admin(request: Request) -> None:
        token = settings.admin_token
        given = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or request.query_params.get(
            "token", ""
        )
        if not token or not hmac.compare_digest(given.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="admin token required", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/admin", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
    async def admin(request: Request):
        return render_admin(request.app.state.store, request.app.state.service, settings)

    if settings.serve_prototype:
        proto = PROJECT_ROOT / "prototype"
        if proto.is_dir():
            app.mount("/prototype", StaticFiles(directory=Path(proto), html=True), name="prototype")

    return app


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
