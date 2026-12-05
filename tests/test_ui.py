from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from policypilot.ui.client import NOT_READY, UNAVAILABLE

APP = str(Path(__file__).parents[1] / "src" / "policypilot" / "ui" / "app.py")
URL = "http://localhost:8000/ask"

ANSWER = {
    "answer": "The overdraft fee is $29 per item [POL-OVD-002].",
    "citations": [
        {
            "chunk_id": "POL-OVD-002",
            "doc_id": "POL-OVD",
            "doc_title": "Overdraft and Insufficient Funds Policy",
            "section": "Overdraft Fee",
            "text": "The overdraft fee is $29 per item.",
        }
    ],
    "refused": False,
    "refusal_reason": None,
}
REFUSAL = {
    "answer": "I can only answer questions about the bank's policies.",
    "citations": [],
    "refused": True,
    "refusal_reason": "out_of_scope",
}


def _response(status: int, body: dict | None = None) -> httpx.Response:
    return httpx.Response(status, json=body or {}, request=httpx.Request("POST", URL))


def _ask(side_effect, question="What is the overdraft fee?") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    with patch("httpx.post", side_effect=side_effect) as post:
        at.run()
        at.chat_input[0].set_value(question).run()
    at.post_mock = post
    return at


def test_notice_visible_on_load():
    at = AppTest.from_file(APP).run()
    assert "synthetic" in at.info[0].value
    assert not at.exception


def test_answer_with_citation_expander():
    at = _ask(lambda *a, **k: _response(200, ANSWER))
    assert at.post_mock.call_args.kwargs["json"] == {"question": "What is the overdraft fee?"}
    assert any("$29 per item" in m.value for m in at.markdown)
    assert [e.label for e in at.expander] == [
        "POL-OVD-002 · Overdraft and Insufficient Funds Policy"
    ]
    expander_text = [m.value for m in at.expander[0].markdown]
    assert "**Overdraft Fee**" in expander_text
    assert "The overdraft fee is $29 per item." in expander_text
    assert not at.warning and not at.error
    # History persists across reruns.
    assert len(at.session_state.messages) == 2


def test_refusal_shown_as_warning_without_citations():
    at = _ask(lambda *a, **k: _response(200, REFUSAL), "Capital of France?")
    assert at.warning[0].value == REFUSAL["answer"]
    assert not at.expander


def test_api_down_shows_readable_error():
    def refuse(*a, **k):
        raise httpx.ConnectError("connection refused", request=httpx.Request("POST", URL))

    at = _ask(refuse)
    assert at.error[0].value == UNAVAILABLE
    assert not at.exception


def test_api_not_ready_shows_ingestion_message():
    at = _ask(lambda *a, **k: _response(503, {"detail": "ingestion needed"}))
    assert at.error[0].value == NOT_READY
