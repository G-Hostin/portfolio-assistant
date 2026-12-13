import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from assistant.api import create_app
from assistant.llm import FakeLLM
from assistant.store import Store


@pytest.fixture()
def client(settings, built, fake_llm):
    store = Store(settings.db_path)
    app = create_app(settings, llm=fake_llm, store=store)
    with TestClient(app) as c:
        c.store = store
        yield c


def test_health(client, built):
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["index_version"] == built.version and body["chunks"] > 0


def test_health_degraded_without_index(settings, fake_llm, tmp_path):
    s = replace(settings, indexes_dir=tmp_path / "empty")
    with TestClient(create_app(s, llm=fake_llm, store=Store(":memory:"))) as c:
        r = c.get("/v1/health")
        assert r.status_code == 503 and r.json()["status"] == "degraded"
        ask = c.post("/v1/ask", json={"question": "credit?"})
        assert ask.status_code == 200 and ask.json()["status"] == "no_index"


def test_ask_json(client, built):
    r = client.post("/v1/ask", json={"question": "Tell me about credit scoring", "lang": "en", "session_id": "s1"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"interaction_id", "answer", "sources", "actions", "index_version", "latency_ms"}
    assert body["index_version"] == built.version
    assert body["sources"][0]["id"] == "credit-scoring"
    assert body["actions"][0] == {
        "type": "open_demo",
        "slug": "credit-scoring",
        "label": "Open the demo: Credit Risk Scoring",
        "url": body["sources"][0]["url"],
    }


def test_ask_rejects_long_question(client):
    r = client.post("/v1/ask", json={"question": "a" * 501})
    assert r.status_code == 422 and r.json()["error"] == "question_too_long"


def test_ask_rejects_bad_payload(client):
    assert client.post("/v1/ask", json={"question": ""}).status_code == 422
    assert client.post("/v1/ask", json={"question": "hi", "lang": "de"}).status_code == 422


def _parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_ask_stream_sse(client):
    with client.stream("POST", "/v1/ask/stream", json={"question": "credit scoring?"}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join(r.iter_text())
    events = _parse_sse(text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done" and kinds.count("delta") > 3
    streamed = "".join(d["text"] for k, d in events if k == "delta")
    done = events[-1][1]
    assert streamed.strip() == done["answer"]
    assert done["actions"][0]["slug"] == "credit-scoring"


def test_stream_guard_errors_are_http_errors(client):
    r = client.post("/v1/ask/stream", json={"question": "b" * 600})
    assert r.status_code == 422


def test_rate_limit_returns_429(client, settings):
    for i in range(settings.rate_per_minute):
        assert client.post("/v1/ask", json={"question": f"credit {i}?"}).status_code == 200
    r = client.post("/v1/ask", json={"question": "credit again?"})
    assert r.status_code == 429 and r.headers["retry-after"] == "60"


def test_feedback(client):
    iid = client.post("/v1/ask", json={"question": "credit?"}).json()["interaction_id"]
    assert client.post("/v1/feedback", json={"interaction_id": iid, "rating": 1, "comment": "clear"}).status_code == 200
    assert client.post("/v1/feedback", json={"interaction_id": iid, "rating": 5}).status_code == 422
    assert client.post("/v1/feedback", json={"interaction_id": "unknown-id-123", "rating": -1}).status_code == 404
    rows = client.store.query("SELECT rating, comment FROM feedback")
    assert rows == [{"rating": 1, "comment": "clear"}]


def test_stats_are_public_aggregates(client):
    client.post("/v1/ask", json={"question": "credit?"})
    body = client.get("/v1/stats").json()
    assert body["questions"] == 1
    assert "question" not in json.dumps(body).replace('"questions"', "")


def test_metrics_prometheus(client):
    client.post("/v1/ask", json={"question": "credit?"})
    text = client.get("/metrics").text
    assert "assistant_questions_total" in text and "assistant_latency_seconds_bucket" in text
    assert "assistant_daily_budget_left_eur" in text


def test_admin_requires_token(client):
    assert client.get("/admin").status_code == 401
    assert client.get("/admin?token=wrong").status_code == 401
    client.post("/v1/ask", json={"question": "credit?"})
    r = client.get("/admin", headers={"Authorization": "Bearer secret-admin"})
    assert r.status_code == 200 and "Portfolio Assistant" in r.text and "Index versions" in r.text


def test_admin_disabled_without_configured_token(settings, built, fake_llm):
    s = replace(settings, admin_token=None)
    with TestClient(create_app(s, llm=fake_llm, store=Store(":memory:"))) as c:
        assert c.get("/admin?token=").status_code == 401


def test_cors_allows_only_the_site(client):
    ok = client.options(
        "/v1/ask", headers={"Origin": "https://gregoryhostin.com", "Access-Control-Request-Method": "POST"}
    )
    assert ok.headers.get("access-control-allow-origin") == "https://gregoryhostin.com"
    bad = client.options("/v1/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_provider_outage_gives_a_polite_answer(settings, built):
    with TestClient(create_app(settings, llm=FakeLLM(fail=True), store=Store(":memory:"))) as c:
        r = c.post("/v1/ask", json={"question": "Parle-moi du scoring de crédit"})
        assert r.status_code == 200
        assert r.json()["status"] == "fallback" and "formulaire de contact" in r.json()["answer"]
