# Portfolio Assistant API (P15). Not built on the development Mac (no Docker there): built by CD.
# Two stages: dependencies resolved with uv from the lock file, then a slim runtime without uv.

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 10001 assistant
WORKDIR /app
COPY --from=build --chown=assistant:assistant /app/.venv /app/.venv
COPY --from=build --chown=assistant:assistant /app/src /app/src
COPY --chown=assistant:assistant eval ./eval
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ASSISTANT_INDEXES_DIR=/srv/indexes \
    ASSISTANT_DATA_DIR=/srv/data \
    TRUST_PROXY=1
RUN mkdir -p /srv/indexes /srv/data && chown -R assistant:assistant /srv
USER assistant
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8100/v1/health', timeout=4).status == 200 else 1)"
# Same command as `uv run assistant serve --host 0.0.0.0 --port 8100` (verified locally).
CMD ["assistant", "serve", "--host", "0.0.0.0", "--port", "8100"]
