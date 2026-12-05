from policypilot.config import Settings


def test_defaults_load_without_env_file(monkeypatch):
    for var in ("OPENAI_API_KEY", "CHAT_MODEL", "RELEVANCE_THRESHOLD", "MAX_TOOL_CALLS", "API_URL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.openai_api_key is None
    assert s.chat_model == "gpt-4o-mini"
    assert s.embedding_model == "text-embedding-3-small"
    assert (s.bm25_k, s.vector_k, s.rrf_k, s.rerank_top_n) == (20, 20, 60, 5)
    assert s.max_tool_calls == 4
    assert s.max_question_length == 1000
    assert s.api_url == "http://localhost:8000"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MAX_TOOL_CALLS", "2")
    assert Settings(_env_file=None).max_tool_calls == 2
