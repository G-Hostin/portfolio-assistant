# Portfolio Assistant (P15)

A small RAG assistant that answers recruiters' questions about Gregory Hostin's work. It is **run as a
production service**, with a versioned index, an evaluation gate, guardrails, logging, monitoring and
CI/CD.

> « A-t-il déjà mis un modèle en production ? » → a short answer (EN or FR), its sources and a button
> that opens the right demo. The assistant says it is an AI, answers only from the portfolio, and
> politely declines off-topic, private or manipulative questions.

The French documentation for the P15 report is in `docs/`: `audit-p7.md`, `decisions.md`,
`costs.md`, `architecture.md` and `runbook.md`. The latest evaluation results are summarised in the
README at the root of this repository.

- Corpus: `../content/` (shared with the site), with only the English pages embedded.
- Measured on the live server (14 test questions, `docs/measure-20261006.json`): first word p50 0.81 s
  and p95 1.86 s, full answer p50 1.84 s, 0.00031 € per generated answer, 93 → 101 MB RSS.
- The site's panel was tested end to end against this API with Playwright (`scripts/site_e2e.mjs`,
  `docs/site-e2e-result.json`, `docs/site-panel-*.png`).
- Models: `ministral-14b-latest` (answers) with a fallback to `ministral-8b-latest`; the judge is
  picked automatically (see `docs/decisions.md` D5 and D6).

## Quick start

```bash
cp .env.example .env            # then set MISTRAL_API_KEY, ADMIN_TOKEN, IP_HASH_SALT
uv sync
uv run assistant validate       # check ../content (schema, discretion terms, links)
uv run assistant build          # new immutable index version (embeddings cached by fingerprint)
uv run assistant eval latest    # golden set + LLM judge -> report, gate result stored in the manifest
uv run assistant promote latest # refused if the gate failed
uv run assistant serve          # http://127.0.0.1:8100  (docs: /docs)
```

To try the prototype widget, set `SERVE_PROTOTYPE=1`, then open
http://127.0.0.1:8100/prototype/?lang=fr. Its links point to the site at `?site=` (default
http://localhost:3100).

Other commands: `versions`, `rollback [--to v…]`, `purge`, `judge-logs`, `ask "question"`, `info`.

- Tests (Mistral mocked, no network, no API key): `uv run pytest`.
- Lint: `uv run ruff check . && uv run ruff format --check .`.
- Checks against a running server:
  - `uv run python scripts/live_check.py --rate-limit`: guardrails;
  - `uv run python scripts/measure.py`: latency, cost and memory;
  - `node scripts/site_e2e.mjs`: the site's panel, with the site served on :3100.

## API

| Method | Route | |
|---|---|---|
| POST | `/v1/ask` | `{question, lang?, session_id?}` → `{interaction_id, answer, sources[{id,title,url,type}], actions[{type:"open_demo",slug,label,url}], index_version, latency_ms, lang, refused, status}` |
| POST | `/v1/ask/stream` | same, as Server-Sent Events: `meta` (`interaction_id`), `delta` (`text`)…, optional `replace` (`text`), `done` (full response), `error` |
| POST | `/v1/feedback` | `{interaction_id, rating: 1 \| -1, comment?}` |
| GET | `/v1/health` | active index version and status (503 when no index is loaded) |
| GET | `/v1/stats` | public 30-day aggregates |
| GET | `/metrics` | Prometheus |
| GET | `/admin` | monitoring dashboard (`Authorization: Bearer <ADMIN_TOKEN>`) |

Source URLs are site paths (`/fr/projects/credit-scoring/`, `/en/about/#faq`). Guard errors are
returned as HTTP statuses before the stream starts: 422 (empty, or more than 500 characters) and 429
(rate limits).

Guardrails:

- questions limited to 500 characters;
- 10 questions/min and 60/day per visitor, counted on a salted, daily hash of the IP;
- a daily budget in euros, after which the API sends a fixed "write to me" message;
- CORS limited to gregoryhostin.com (plus localhost:3100 in development);
- timeouts and a fallback model;
- a prompt-injection filter and a discretion check on every answer (generic rules in the code,
  private terms supplied by the `FORBIDDEN_TERMS_EXTRA` environment variable, never committed);
- an answer cache.

## Docker

- `Dockerfile`: Python 3.12 slim, non-root user, healthcheck.
- `docker-compose.yml`: bind-mounted volumes for indexes and SQLite, `mem_limit: 512m`, read-only
  filesystem.

The container runs `assistant serve --host 0.0.0.0 --port 8100`. The CI workflow is
`../.github/workflows/assistant-ci.yml`. The deployment workflow and the server configuration stay in
the private working repository.

## Layout

See `docs/architecture.md`.
