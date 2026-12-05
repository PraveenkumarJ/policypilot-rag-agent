# Design

## Context

The repository is greenfield: it contains only an OpenSpec workspace and no code, toolchain or data. The user fixed the stack (Python, LangChain/LangGraph, Chroma, OpenAI `gpt-4o-mini` + `text-embedding-3-small`, FastAPI, Streamlit, DeepEval, LangSmith). See proposal.md for motivation and the specs for the requirements. This document covers how the pieces fit together.

## Goals / Non-Goals

**Goals:**
- Anyone with an OpenAI key can run the system locally in three commands.
- Every component can be tested in isolation. Unit tests run without network access; tests that call OpenAI are marked and skipped by default.
- Answers can be audited: every answer traces back to chunk IDs a user can inspect.

**Non-Goals:**
- Multi-turn memory. Each question is answered independently; the UI shows history but doesn't send it to the agent.
- Authentication, multi-tenancy or production deployment (Docker or cloud).
- Streaming token responses.
- Document upload or editing the corpus at runtime.

## Decisions

### Project layout and tooling
A single `src/policypilot/` package with subpackages `ingest/`, `retrieval/`, `agent/`, `api/`, `ui/` and `eval/`, plus a shared `config.py` (pydantic-settings, reading `.env`). The toolchain is `uv` for dependencies, `pytest` for tests and `ruff` for linting and formatting, targeting Python 3.11+. A `Makefile` provides the three run commands:

1. `make install`: `uv sync`, then copy `.env.example` to `.env` if it's missing.
2. `make ingest`: build the indexes.
3. `make up`: start uvicorn (port 8000) and Streamlit (port 8501) together.

Plus `make test`, `make lint` and `make eval`. *Alternative:* Docker Compose. Rejected because it adds a build step and slows iteration on a local portfolio project.

### Corpus and chunk IDs
Ten Markdown policy documents in `data/policies/`, each with YAML front matter (`doc_id`, e.g. `POL-OVD`, and `title`) and a "SYNTHETIC — demonstration only" banner, written for a fictional "PolicyPilot Demo Bank". Chunking first splits on Markdown headings, so every chunk belongs to exactly one section. Each section is then split with a recursive character splitter (about 800 characters, 100 overlap). Chunk IDs are `{doc_id}-{NNN}`, numbered in document order. Chunks and metadata go to `data/processed/chunks.jsonl`, which becomes the source for the BM25 index. *Alternative:* content-hash IDs. Rejected because humans can't read them in citations, and they don't make eval gold labels any more stable.

### Indexes
- **Vector:** Chroma persistent client at `.chroma/`, collection `policies`, using `text-embedding-3-small`. Ingestion deletes and recreates the collection, which meets the "replace earlier contents" requirement.
- **Keyword:** `rank-bm25` (via LangChain's `BM25Retriever`), built in memory at startup from `chunks.jsonl` with lowercase plus simple tokenisation. At this corpus size (around 150–250 chunks) rebuilding takes milliseconds, so the BM25 index is never written to disk.
- Ingestion checks for `OPENAI_API_KEY` before deleting anything, so a missing key leaves the indexes intact.

### Retrieval pipeline
`HybridRetriever.search(query) -> list[ScoredChunk]`:
1. BM25 top 20 and vector top 20.
2. RRF with k=60 (a pure function, unit-tested with hand-built rankings).
3. The top 20 fused candidates are reranked by the local cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`.
4. Return the top 5 with rerank scores.

*Alternatives for reranking:* Cohere Rerank (better quality, but needs a second API key, which breaks the spec's no-extra-credentials requirement) and LLM-as-reranker with `gpt-4o-mini` (adds latency and cost to every tool call). The cross-encoder downloads about 90 MB once, on first use; `make ingest` pre-downloads it so the first question isn't slow.

### Agent graph (LangGraph)
A custom `StateGraph` rather than the prebuilt `create_react_agent`, because the guardrail and citation validation need their own nodes:

```
START → guardrail ──out_of_scope──────────────────────► refuse → END
            │in_scope
            ▼
          agent ⇄ tools(search_policies)   (≤ 4 tool calls)
            │final draft
            ▼
       validate_citations ──no valid citations──► refuse → END
            │
            ▼
           END
```

- **State:** `question`, `messages`, `retrieved` (a dict from chunk ID to chunk, accumulated over every tool call), `tool_calls`, `answer`, `citations`, `refused`, `refusal_reason`.
- **`search_policies(query: str)`** returns the chunks formatted as `[CHUNK_ID] (title › section)\ntext` and merges them into `retrieved`. If the best rerank score is below the relevance threshold, the tool returns a "no relevant policy found" message instead, and the system prompt tells the model to decline in that case.
- **The system prompt** says to use only text from tool results, to cite every claim with `[CHUNK_ID]`, and to answer "the policies don't specify" when evidence is missing.
- **`validate_citations`** extracts IDs with the regex `\[([A-Z]+-[A-Z]+-\d{3})\]`, drops any ID not in `retrieved`, and builds the citation list in first-cited order. If no valid ID remains, it routes to `refuse` with reason `not_covered`.
- **Tool-call limit:** a conditional edge counts tool calls. Once the limit is reached, it forces a final answer with no tools bound. If that answer has no valid citations, validation refuses it as `not_covered`.

### Guardrail
Two layers:
1. **Pre-retrieval classifier:** a `gpt-4o-mini` call with structured output (`{in_scope: bool, reason: str}`) and a few-shot prompt covering bank-policy questions, general knowledge, investment advice, prompt injection and customer-data requests. Customer-data requests get a dedicated refusal message.
2. **Post-retrieval relevance threshold:** a minimum cross-encoder score for the top chunk, configurable through `RELEVANCE_THRESHOLD`. The default is calibrated during implementation against the eval set's out-of-scope and answerable questions, and recorded in config.

*Alternative:* embedding similarity to a "banking" centroid. Rejected because it handles injection and financial-advice cases poorly.

### API and UI
FastAPI app with pydantic request and response models that match the qa-api spec. The graph and retriever are built once in a lifespan handler. If `chunks.jsonl` or the Chroma collection is missing, the app still starts, `/health` returns 503, and `/ask` returns 503. OpenAI exceptions are mapped to 502 with a generic body. The Streamlit app calls the API over `httpx`, using `API_URL` (default `http://localhost:8000`), and keeps history in `st.session_state`. Citations are shown in `st.expander` items and refusals with `st.warning`.

### Evaluation
- **Dataset:** `eval/dataset.jsonl` with 30 hand-written entries (24 answerable, 6 out of scope), with gold chunk IDs taken from the deterministic `chunks.jsonl`. A pytest test asserts the dataset's shape and that every gold ID exists.
- **Harness:** `python -m policypilot.eval.run` (`make eval`) runs the graph on each question and builds DeepEval `LLMTestCase`s, with `retrieval_context` set to the texts of the chunks retrieved in that run. Metrics:
  - DeepEval `FaithfulnessMetric` (judge model `gpt-4o-mini`, configurable through `EVAL_JUDGE_MODEL`).
  - A custom deterministic DeepEval `BaseMetric` called `CitationAccuracy`, which computes F1 of cited versus gold IDs, scores refused answerable questions as 0, and is unit-tested.
  - Refusal correctness, computed directly from the `refused` flag.
- **Output:** `eval/results/<timestamp>.json` holds per-question scores, and `eval/results/summary.md` holds the aggregates. Both are committed, so the README's numbers can be traced to a run.
- **Tracing:** LangSmith tracing is enabled through the standard `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` environment variables. The eval wraps each run with `tracing_context`/`RunnableConfig` metadata and tags `eval_run=<timestamp>`, so the 30 traces group together. When those variables are unset, LangChain doesn't trace and needs no code path.
- **Targets (not enforced as gates):** faithfulness ≥ 0.85, citation accuracy ≥ 0.75, out-of-scope refusal rate = 1.0, false-refusal rate ≤ 0.10. The README reports the measured values even if they miss these targets.

### README
Covers the purpose, the synthetic-data disclaimer, a Mermaid architecture diagram (ingest → indexes; question → guardrail → agent ⇄ hybrid retriever → validator → API/UI; LangSmith side channel), the three run commands, required environment variables, an eval results table copied from `summary.md`, and the repository layout.

## Risks / Trade-offs

- [The LLM judge for faithfulness is noisy, so scores move between runs] → Pin the judge model and temperature 0, report the run timestamp, and treat changes under about 0.03 as noise.
- [Gold chunk IDs go stale if a policy document is edited] → The pytest gold-ID check fails right away, and chunk IDs only change when the corpus does.
- [Downloading the cross-encoder needs Hugging Face network access on first run] → `make ingest` pre-downloads it; the README notes this.
- [The relevance threshold is tuned on the same eval set it's scored on, which overfits] → Calibrate it only on the score distributions of a few held-out probe questions, not on eval outcomes, and document the chosen value.
- [The guardrail classifier adds one LLM call (latency and cost) per question] → `gpt-4o-mini` is cheap and fast; it's acceptable for a demo.
- [Citation validation can't catch a valid ID attached to an unsupported claim] → The faithfulness metric measures this in evaluation; runtime claim checking is out of scope.
- [A plain `make up` process pair has no supervisor] → Fine for local demos; a production deployment is a non-goal.
