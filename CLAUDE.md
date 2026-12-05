# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

PolicyPilot is a RAG agent that answers banking-policy questions only from a synthetic policy corpus, cites the chunk IDs it used, refuses out-of-scope questions, and measures its own faithfulness. The source-of-truth requirements are the seven capability specs in `openspec/specs/`; check them before changing behavior. The change that built the system, with its design rationale and task notes, is archived at `openspec/changes/archive/2026-12-04-build-policypilot-rag-agent/`.

## Commands

Toolchain: Python 3.11+ (`.python-version` pins 3.12), `uv`, `pytest`, `ruff`. Runtime needs `OPENAI_API_KEY` in `.env`.

- `make install`: `uv sync`, then create `.env` from `.env.example` if missing
- `make ingest` (`uv run python -m policypilot.ingest`): chunk `data/policies/` into `data/processed/chunks.jsonl`, rebuild the Chroma collection in `.chroma/`, pre-download the cross-encoder
- `make up`: uvicorn API on :8000 and Streamlit UI on :8501 together (`make api` / `make ui` run one with reload)
- `make test`: unit tests only; they must not need network access
- `make integration` (`uv run pytest -m integration`): tests that call OpenAI or load the reranker; need `make ingest` first. The `integration` marker is excluded by default through `addopts`.
- Single test: `uv run pytest tests/test_graph.py::test_in_scope_question_answered_with_citations`
- `make lint` (ruff check + format check); `make format` applies fixes. Line length is 100, and ruff does not wrap long f-strings, so split them by hand.
- `make eval` (`uv run python -m policypilot.eval.run`, `--limit N` for a quick partial run): makes real OpenAI calls and writes `eval/results/<timestamp>.json` and `summary.md`, which are committed on purpose.

## Architecture

Single package `src/policypilot/`: `config.py` (pydantic-settings), `models.py` (`Chunk`, `ScoredChunk`, `AgentResult`, shared by every layer), and subpackages `ingest/`, `retrieval/`, `agent/`, `api/`, `ui/`, `eval/`.

- **Chunk IDs are a contract.** Chunking splits on Markdown headings, then recursively at 800/100; the synthetic banner and empty headings produce no chunks. IDs are `{doc_id}-{NNN}` in document order (e.g. `POL-OVD-003`), and doc IDs must match `[A-Z]+-[A-Z]+` so that chunk IDs match the citation regex `\[([A-Z]+-[A-Z]+-\d{3})\]`. Editing a policy can renumber its chunks, so update the gold IDs in `eval/dataset.jsonl` with it; `tests/test_eval_dataset.py` fails on any missing gold ID.
- **Ingestion** checks for `OPENAI_API_KEY` and computes all embeddings before deleting the old collection, so a failure leaves the existing indexes intact. `chunks.jsonl` is the BM25 source and the chunk lookup; Chroma stores `Chunk.index_text` (title + section + text), which is also what BM25 and the reranker score.
- **Retrieval** (`HybridRetriever.search`): BM25 top 20 + vector top 20 → `reciprocal_rank_fusion` (k=60) → cross-encoder rerank → top 5 with raw logit scores. `from_settings` raises if the indexes are missing or out of sync.
- **Agent** (`agent/graph.py`): a custom `StateGraph`, not `create_react_agent`: `guardrail` → `agent` ⇄ `tools` → `validate_citations`, with `refuse` branches. The `tools` node is custom rather than a `ToolNode`: it merges results into the `retrieved` state, counts tool calls and enforces `MAX_TOOL_CALLS`. `search_policies_schema` exists only so the model can see the tool's schema. After the limit, the agent is invoked without tools.
- **Guardrail:** the classifier's `category` decides scope, and `in_scope` is derived from it, because the model tends to mark in-scope topics the corpus lacks as out of scope. Coverage is the job of `RELEVANCE_THRESHOLD` (-5.0, calibrated on the held-out probes in `tests/test_threshold.py`, never on the eval set; rationale in `config.py`). In-scope but uncovered questions must come out as `not_covered`, not `out_of_scope`.
- **Refusals** (`agent/refusals.py`): `refused`, `refusal_reason` in {`out_of_scope`, `not_covered`}, message, empty citations. Customer-data requests get `CUSTOMER_DATA_MESSAGE`.
- **API** (`api/main.py`): `create_app(loader)` takes a loader returning `Resources(ask, chunk_count)`; tests pass stubs. If loading fails, the app still starts and `/health` and `/ask` return 503. `openai.OpenAIError` → 502 with a generic body. Indexes are loaded once, so re-running `make ingest` under a running API makes `/ask` return 503 (Chroma `NotFoundError`) until the API is restarted. The UI calls the API via `ui/client.py` (`httpx.post`, mocked in `AppTest` tests).
- **Eval:** `evaluate()` takes injectable `ask` and `faithfulness` functions; each run is tagged and given metadata `eval_run=<timestamp>`. A refused answerable question scores 0 on faithfulness and citation accuracy.
- **Tracing:** LangSmith only through the `LANGSMITH_*` env vars. `get_settings()` exports `.env` into `os.environ` (without overriding) because LangChain reads tracing settings from the environment; `tests/conftest.py` forces `LANGSMITH_TRACING=false`. The configured LangSmith key is tracing-only, so runs cannot be read back through the API.
- Test doubles live in `tests/fakes.py` (`ScriptedChatModel`, `StubRetriever`, `guardrail_returning`); `tmp_settings` in `conftest.py` redirects build outputs to `tmp_path`.

Build outputs (`.chroma/`, `data/processed/`) are gitignored and regenerated by `make ingest`. The corpus must stay synthetic, with no real institution, brand or customer data (`tests/test_corpus.py` checks the banner and scans for PII patterns).

## OpenSpec workflow

The project uses [OpenSpec](https://github.com/Fission-AI/OpenSpec) with the `spec-driven` schema. Work moves through propose → apply → archive: in-progress changes live in `openspec/changes/<name>/`, completed ones in `openspec/changes/archive/`, and source-of-truth specs in `openspec/specs/` (filled when a change is archived or synced).

Use the OpenSpec skills rather than editing these directories by hand: `openspec-propose`, `openspec-explore`, `openspec-apply-change`, `openspec-update-change`, `openspec-sync-specs` and `openspec-archive-change` (or `openspec` when unsure which applies).
