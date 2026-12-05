"""Central settings, read from environment variables and an optional `.env` file."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI
    openai_api_key: str | None = None
    chat_model: str = "gpt-4o-mini"
    guardrail_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    eval_judge_model: str = "gpt-4o-mini"

    # Paths
    policies_dir: Path = PROJECT_ROOT / "data" / "policies"
    chunks_path: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    chroma_dir: Path = PROJECT_ROOT / ".chroma"
    chroma_collection: str = "policies"
    eval_dataset_path: Path = PROJECT_ROOT / "eval" / "dataset.jsonl"
    eval_results_dir: Path = PROJECT_ROOT / "eval" / "results"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval
    bm25_k: int = 20
    vector_k: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 20
    rerank_top_n: int = 5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Minimum cross-encoder score (raw ms-marco logit) of the top reranked chunk for
    # search_policies to return evidence. Calibrated on held-out probe questions in
    # tests/test_threshold.py, not on the eval set: in-corpus probes scored -3.3 to 9.0,
    # missing-topic probes -10.7 to -7.8, with two lexical near-misses (mortgage rates
    # -4.2, credit-card limit -0.0). -5.0 passes every in-corpus probe and blocks the
    # clear misses; near-misses reach the model, whose prompt says to decline, and the
    # citation validator then refuses them as not_covered. Raising it trades false
    # refusals of paraphrased questions for fewer near-misses.
    relevance_threshold: float = -5.0

    # Agent
    max_tool_calls: int = 4

    # API / UI
    max_question_length: int = 1000
    api_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    # LangChain reads LANGSMITH_* from the process environment, not from Settings, so
    # export .env too (without overriding variables that are already set). With the
    # variables unset, tracing stays off and there is no tracing code path.
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings()
