import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from policypilot.agent.refusals import refusal
from policypilot.api.main import (
    INDEXES_CHANGED,
    INGESTION_NEEDED,
    PROVIDER_ERROR,
    Resources,
    create_app,
)
from policypilot.models import AgentResult
from tests.fakes import chunk

ANSWER = AgentResult(answer="Fee is $29 [POL-OVD-002].", citations=[chunk("POL-OVD-002")])


def client_for(ask=None, chunk_count=75, fail=False):
    calls = []

    def loader():
        if fail:
            raise FileNotFoundError("chunks.jsonl")

        def recording_ask(q):
            calls.append(q)
            return ask(q)

        return Resources(ask=recording_ask, chunk_count=chunk_count)

    client = TestClient(create_app(loader))
    client.calls = calls
    return client


def test_health_ok():
    with client_for(lambda q: ANSWER) as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "chunks": 75}


def test_health_and_ask_503_when_indexes_missing():
    with client_for(fail=True) as c:
        h = c.get("/health")
        a = c.post("/ask", json={"question": "What is the overdraft fee?"})
    assert h.status_code == 503 and "ingestion needed" in h.json()["detail"]
    assert a.status_code == 503 and a.json()["detail"] == INGESTION_NEEDED


def test_ask_answered():
    with client_for(lambda q: ANSWER) as c:
        r = c.post("/ask", json={"question": "  What is the overdraft fee?  "})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False and body["refusal_reason"] is None
    assert body["citations"] == [
        {
            "chunk_id": "POL-OVD-002",
            "doc_id": "POL-OVD",
            "doc_title": "Title",
            "section": "Sec",
            "text": "text",
        }
    ]
    assert c.calls == ["What is the overdraft fee?"]


def test_ask_refused():
    with client_for(lambda q: refusal("out_of_scope")) as c:
        r = c.post("/ask", json={"question": "Capital of France?"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is True and body["refusal_reason"] == "out_of_scope"
    assert body["citations"] == []


@pytest.mark.parametrize("payload", [{"question": "   "}, {"question": ""}, {}, {"question": None}])
def test_ask_rejects_missing_or_blank_question(payload):
    with client_for(lambda q: ANSWER) as c:
        r = c.post("/ask", json=payload)
        assert r.status_code == 422
        assert c.calls == []


def test_ask_rejects_oversized_question():
    with client_for(lambda q: ANSWER) as c:
        assert c.post("/ask", json={"question": "x" * 1000}).status_code == 200
        assert c.post("/ask", json={"question": "x" * 1001}).status_code == 422


def test_ask_maps_provider_error_to_502_without_leaking():
    def boom(q):
        req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        raise openai.APIConnectionError(message="secret sk-test-123 detail", request=req)

    with client_for(boom) as c:
        r = c.post("/ask", json={"question": "What is the overdraft fee?"})
    assert r.status_code == 502
    assert r.json() == {"detail": PROVIDER_ERROR}
    assert "sk-" not in r.text and "Traceback" not in r.text


def test_ask_503_when_collection_recreated_under_running_api():
    import chromadb.errors

    def gone(q):
        raise chromadb.errors.NotFoundError("Collection [x] does not exist.")

    with client_for(gone) as c:
        r = c.post("/ask", json={"question": "What is the overdraft fee?"})
    assert r.status_code == 503
    assert r.json() == {"detail": INDEXES_CHANGED}
