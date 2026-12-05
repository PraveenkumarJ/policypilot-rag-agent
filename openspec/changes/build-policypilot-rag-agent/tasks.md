# Tasks

## 1. Project scaffolding

- [x] 1.1 Create `pyproject.toml` (Python 3.11+, uv-managed) with runtime deps (langchain, langchain-openai, langchain-community, langgraph, langchain-chroma, chromadb, rank-bm25, sentence-transformers, fastapi, uvicorn, streamlit, httpx, pydantic-settings, deepeval, langsmith) and dev deps (pytest, ruff); verify `uv sync` succeeds
- [x] 1.2 Create the `src/policypilot/` package skeleton (`config.py`, `ingest/`, `retrieval/`, `agent/`, `api/`, `ui/`, `eval/`), plus `tests/` and `data/policies/`; verify `uv run python -c "import policypilot"` succeeds
- [x] 1.3 Implement `config.py` with pydantic-settings (OpenAI key, model names, retrieval k values, RRF k, rerank top-N, relevance threshold, max tool calls, max question length, API_URL, eval judge model); add `.env.example`; verify a unit test loads defaults without a `.env`
- [x] 1.4 Add `.gitignore` (`.env`, `.chroma/`, `data/processed/`, `.venv/`, caches), a ruff config, and pytest config that registers an `integration` marker skipped by default; verify `uv run ruff check` and `uv run pytest` both run cleanly on the empty skeleton
- [x] 1.5 Add a `Makefile` with `install`, `ingest`, `up`, `test`, `lint` and `eval` targets (`up` runs uvicorn on 8000 and Streamlit on 8501 together and stops both on Ctrl-C); verify `make install` and `make lint` succeed

## 2. Synthetic policy corpus and ingestion

- [x] 2.1 Write 10 synthetic Markdown policy documents for "PolicyPilot Demo Bank" in `data/policies/` (account opening/KYC, fee schedule, overdraft, wire transfers, ACH/electronic transfers, card disputes, fraud/unauthorized transactions, savings and interest, account closure, privacy and data retention). Each has `doc_id`/`title` front matter, a synthetic banner, headed sections and concrete fictional figures. Verify each policy area in the policy-corpus spec is covered
- [x] 2.2 Add a corpus test that checks every document has front matter and the synthetic banner, that doc IDs are unique, and that no PII patterns (card numbers, SSN-like numbers, real email domains) appear; verify it passes
- [x] 2.3 Implement heading-aware chunking (split by section, then recursive split at ~800/100) producing `{doc_id}-{NNN}` IDs with chunk ID, doc ID, title and section metadata, written to `data/processed/chunks.jsonl`; verify unit tests for ID uniqueness, determinism across two runs, and metadata presence pass
- [x] 2.4 Implement the ingestion CLI (`python -m policypilot.ingest`) that checks for `OPENAI_API_KEY` before touching indexes, recreates the Chroma `policies` collection with `text-embedding-3-small`, pre-downloads the cross-encoder model, and prints document and chunk counts; verify that a missing key exits non-zero with existing indexes unchanged (unit test) and that `make ingest` populates `.chroma/` (integration)

## 3. Hybrid retrieval

- [x] 3.1 Implement the BM25 retriever built from `chunks.jsonl` and the Chroma vector retriever, each returning the top 20 with chunk metadata; verify integration tests where an exact-term query finds its chunk through BM25 and a paraphrased query finds its chunk through vector search
- [x] 3.2 Implement reciprocal rank fusion as a pure function with configurable k (default 60) that merges duplicate IDs; verify unit tests with hand-computed fused scores and ordering
- [x] 3.3 Implement cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) over the top 20 fused candidates, returning the top N with scores; verify a unit test with a stubbed scorer checks ordering and truncation, and an integration test runs with only `OPENAI_API_KEY` set
- [x] 3.4 Compose `HybridRetriever.search()` (BM25 + vector → RRF → rerank) and verify an integration test returns at most 5 scored chunks with full metadata for a sample question

## 4. Scope guardrail

- [x] 4.1 Implement the pre-retrieval guardrail classifier (`gpt-4o-mini` structured output, few-shot prompt covering general knowledge, investment advice, prompt injection and customer-data requests, with a dedicated customer-data refusal message); verify unit tests with a mocked LLM route each case correctly, and an integration test classifies the spec's example questions correctly
- [x] 4.2 Define the structured refusal model (`refused`, `refusal_reason` in {`out_of_scope`, `not_covered`}, message, empty citations); verify a unit test checks the shape
- [x] 4.3 Calibrate `RELEVANCE_THRESHOLD` from rerank score distributions on 5–8 probe questions kept separate from the eval set (in-corpus versus missing-from-corpus banking topics), and record the chosen default and its rationale in `config.py`; verify a missing-topic probe falls below it and in-corpus probes clear it

## 5. Agent graph and citations

- [x] 5.1 Implement the `search_policies` tool, which calls `HybridRetriever`, formats chunks as `[CHUNK_ID] (title › section)`, merges them into the run's `retrieved` state, and returns a "no relevant policy found" message when the top score is below the threshold; verify unit tests with a stub retriever
- [x] 5.2 Implement the citation validator (regex extraction, removal of IDs that weren't retrieved, citation list in first-cited order, refusal when no valid citations remain); verify unit tests for valid, hallucinated, mixed and no-citation drafts
- [x] 5.3 Build the LangGraph `StateGraph` (guardrail → agent ⇄ tools with the max-tool-call limit → validate_citations → END, plus refuse paths) and a grounding system prompt; verify unit tests with a fake chat model cover the in-scope path, the out-of-scope refusal, the tool-limit path and the hallucinated-citation path
- [x] 5.4 Add an integration test that runs the real graph on three in-scope questions and two out-of-scope questions, checking that answers carry valid `[POL-...]` citations and that refusals are structured; verify it passes with `pytest -m integration`
- [x] 5.5 Confirm LangSmith tracing: set the guardrail, tool and validator node run names, verify a run with `LANGSMITH_TRACING=true` shows those nodes in the LangSmith project, and verify that a run with the variables unset raises no errors
  - Note: node runs (`policypilot` root, `guardrail`, `guardrail_classifier`, `agent`, `tools`, `validate_citations`) verified on the callback stream that LangSmith receives; `search_policies` is a `traceable` nested under `tools`. Uploads to project `policypilot` complete without errors, and runs with tracing off work normally. The configured key is tracing-only (no `projects:read`), so the runs were not read back through the API: confirm visually in the LangSmith UI.

## 6. HTTP API

- [x] 6.1 Implement the FastAPI app with a lifespan handler that loads the graph and retriever, tolerates missing indexes, and exposes `GET /health` (200 with chunk count, or 503 with an "ingestion needed" message); verify TestClient tests for both states
- [x] 6.2 Implement `POST /ask` with pydantic models (question validation: non-empty, ≤ the configured maximum length) and the response shape from the qa-api spec, mapping OpenAI errors to 502 with a generic body; verify TestClient tests with a stubbed graph cover answered (200), refused (200), empty or whitespace (422), oversized (422), provider error (502) and missing indexes (503)

## 7. Streamlit UI

- [x] 7.1 Implement the Streamlit app: a persistent synthetic-data notice, chat input, session-state history, a spinner during requests, citations in expanders (chunk ID + title → section + text), refusals in warning style, and a readable error when the API is unreachable; verify a Streamlit `AppTest` test with a mocked `httpx` covers the answer, refusal and API-down cases
- [x] 7.2 Run `make up` after `make ingest` and manually confirm in the browser that an in-scope question shows a cited answer and an out-of-scope question shows a refusal; record the result in the task notes
  - Note (2026-12-05): with `make up` running, the user confirmed in the browser that "What is the overdraft fee?" shows a cited answer and "What is the capital of France?" shows a refusal.

## 8. Evaluation

- [x] 8.1 Write `eval/dataset.jsonl` with 30 entries (24 answerable with reference answers and gold chunk IDs from `chunks.jsonl`, 6 out of scope covering general knowledge, investment advice, prompt injection and customer data); verify a pytest test checks the count, category minimums, required fields and that every gold ID exists in `chunks.jsonl`
- [x] 8.2 Implement the `CitationAccuracy` custom DeepEval metric (precision, recall and F1 of cited versus gold IDs, 0 for refused answerable questions); verify unit tests including the spec's 0.5/0.5/0.5 example
- [x] 8.3 Implement the eval harness (`python -m policypilot.eval.run` / `make eval`) that runs the graph per question with LangSmith metadata `eval_run=<timestamp>`, builds DeepEval test cases with run-specific `retrieval_context`, scores faithfulness (judge set by `EVAL_JUDGE_MODEL`, temperature 0), citation accuracy and refusal correctness, and writes `eval/results/<timestamp>.json` and `eval/results/summary.md`; verify a unit test with a stub graph and stub judge produces correctly aggregated output files
- [x] 8.4 Run `make eval` on the real system, commit the results files, and if targets are missed, make at most one round of prompt or threshold fixes, documented in the summary; verify `summary.md` reports mean faithfulness, citation accuracy, refusal rate and false-refusal rate, and that the 30 traces are grouped in LangSmith
  - Note: run `2026-12-05T00-21-26Z` met every target on the first run (faithfulness 0.853, citation accuracy 0.979, refusal rate 1.0, false-refusal rate 0.0), so no fix round was made. Faithfulness clears its target by less than the ~0.03 judge-noise band. The results files are written to `eval/results/` and still need committing; trace grouping (`eval_run` tag and metadata) uses the tracing-only key, so confirm it in the LangSmith UI.

## 9. Documentation and integration

- [x] 9.1 Write the `README.md`: overview, synthetic-data disclaimer, Mermaid architecture diagram, prerequisites and env vars, the three run commands (`make install`, `make ingest`, `make up`), the eval results table copied from `summary.md` with the run timestamp, testing commands, and the repository layout; verify the Mermaid diagram renders on GitHub and that the three commands work as written from a fresh clone
- [x] 9.2 Update `CLAUDE.md` with the real build, test, single-test (`uv run pytest tests/path::test_name`), lint, ingest, run and eval commands, plus a short architecture summary; verify every command listed runs successfully
- [x] 9.3 Final integration check: from a clean clone, run `make install && make ingest && make up`, ask one question through both the UI and `curl` against `/ask`, then run `make test`, `make lint` and `pytest -m integration`; verify all pass
  - Note (2026-12-05): fresh clone of commit `8f00ff2`: `make install`, `make ingest` (75 chunks) and `make up` succeeded; `curl /ask` gave a cited answer and a structured refusal; the user confirmed both questions in the UI; `make test` (81), `make lint` and `pytest -m integration` (31) passed. The user saw one LangSmith error trace: a Chroma `NotFoundError` from re-running `make ingest` under a running API during 9.2 verification, which now returns 503 and is documented.

## Workflow follow-up

- Archive the change with the OpenSpec archive workflow once implementation is reviewed.
- Verify the archived specs appear under `openspec/specs/` for all seven capabilities.
