import os

import pytest

# Tests never send traces, even when .env enables LangSmith (get_settings() exports .env
# without overriding variables that are already set). This also exercises the
# tracing-disabled path in every test that runs the graph.
os.environ["LANGSMITH_TRACING"] = "false"

from policypilot.config import Settings, get_settings


@pytest.fixture
def tmp_settings(tmp_path) -> Settings:
    """Settings that write build outputs under tmp_path and read the real corpus."""
    real = get_settings()
    return Settings(
        _env_file=None,
        openai_api_key=real.openai_api_key,
        chunks_path=tmp_path / "processed" / "chunks.jsonl",
        chroma_dir=tmp_path / "chroma",
        eval_results_dir=tmp_path / "results",
    )
