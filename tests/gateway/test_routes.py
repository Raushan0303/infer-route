from fastapi.testclient import TestClient
from app.main import app


def test_health_endpoint():
    # Changed on purpose (package 14): /v1/health answers as ready, and here
    # Postgres is at a closed port (tests/conftest.py), so it is a 503. The
    # process itself answers: liveness is a 200.
    with TestClient(app) as client:
        live = client.get("/v1/health/live")
        resp = client.get("/v1/health")
    assert live.status_code == 200 and live.json()["service"] == "inferroute"
    assert resp.status_code == 503
    assert resp.json()["service"] == "inferroute" and resp.json()["status"] == "not_ready"


def test_chat_completions_returns_valid_status():
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        # "test" is a pinned model no registered provider serves: an OpenAI-style 404.
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "model_not_found"
