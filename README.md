# PolicyPilot

PolicyPilot is a retrieval-augmented agent that answers banking-policy questions **only** from a fixed policy corpus. It cites the exact chunk IDs it used, refuses out-of-scope questions and questions the policies don't cover, and measures its own faithfulness.

> **Synthetic data only.** The ten policies in `data/policies/` belong to the fictional *PolicyPilot Demo Bank*. They describe no real institution and contain no real customer data. Nothing here is banking advice.

## How it works

```mermaid
flowchart LR
    subgraph Ingest["make ingest"]
        P[data/policies/*.md] --> C[Heading-aware chunker<br/>IDs like POL-OVD-003]
        C --> J[(chunks.jsonl)]
        C --> E[OpenAI embeddings] --> V[(Chroma .chroma/)]
    end

    Q([Question]) --> API[FastAPI /ask]
    UI[Streamlit chat UI] -->|httpx| API
    API --> G{Guardrail<br/>gpt-4o-mini}
    G -->|out of scope| R[Structured refusal]
    G -->|in scope| A[Agent<br/>gpt-4o-mini]
    A <-->|search_policies, at most 4 calls| H[Hybrid retriever]
    J --> B[BM25 top 20]
    V --> VS[Vector top 20]
    H --- B & VS
    B & VS --> F[RRF k=60] --> X[Cross-encoder rerank<br/>top 5 + relevance threshold]
    A --> CV{Citation validator}
    CV -->|no valid citations| R
    CV -->|valid| ANS([Answer with citations])
    A -.-> LS[(LangSmith traces, optional)]
```

- **Retrieval:** BM25 (in memory) and Chroma vector search each return their top 20, which are fused with reciprocal rank fusion and reranked by a local cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, so no extra API key). If the best rerank score is below `RELEVANCE_THRESHOLD`, the tool reports that no relevant policy was found.
- **Agent:** a LangGraph `StateGraph`: guardrail → agent ⇄ `search_policies` → citation validator. The validator keeps only `[POL-XXX-NNN]` citations to chunks retrieved in that run; if none remain, the answer is replaced by a `not_covered` refusal.
- **Refusals** are structured: `refused: true`, `refusal_reason` (`out_of_scope` or `not_covered`), a message, and no citations. Requests for customer data get a dedicated message.

## Quick start

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
make install   # uv sync, then create .env from .env.example; put OPENAI_API_KEY in .env
make ingest    # chunk the policies, build the Chroma index, pre-download the reranker (~90 MB)
make up        # API on http://localhost:8000, chat UI on http://localhost:8501 (Ctrl-C stops both)
```

The first `make ingest` downloads the cross-encoder from Hugging Face, so it needs network access. The API loads the indexes once at startup: after re-running `make ingest`, restart `make up` (until you do, `/ask` returns 503).

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the overdraft fee?"}'
```

`GET /health` returns `{"status": "ok", "chunks": N}`, or 503 until `make ingest` has run. `POST /ask` returns 422 for an empty or oversized question and 502 if OpenAI fails.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | (required) | Chat, guardrail, embeddings and eval judge |
| `CHAT_MODEL` / `GUARDRAIL_MODEL` / `EVAL_JUDGE_MODEL` | `gpt-4o-mini` | Models |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embeddings (re-run `make ingest` after changing) |
| `RELEVANCE_THRESHOLD` | `-5.0` | Minimum top rerank score; calibration notes in `src/policypilot/config.py` |
| `MAX_TOOL_CALLS` | `4` | Searches per question |
| `MAX_QUESTION_LENGTH` | `1000` | Longest accepted question |
| `API_URL` | `http://localhost:8000` | Where the UI sends questions |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | unset | Optional LangSmith tracing |

## Evaluation

`make eval` runs the agent on the 30 questions in `eval/dataset.jsonl` (24 answerable with gold chunk IDs, 6 out of scope). It writes per-question scores to `eval/results/<timestamp>.json` and a summary to `eval/results/summary.md`. Faithfulness is scored by DeepEval with a `gpt-4o-mini` judge at temperature 0. Citation accuracy is the F1 of cited versus gold chunk IDs, and a refused answerable question scores 0 on both.

Results from run `2026-12-05T00-21-26Z`:

| Metric | Value | Target |
| --- | --- | --- |
| Mean faithfulness | 0.853 | ≥ 0.85 |
| Mean citation accuracy (F1) | 0.979 | ≥ 0.75 |
| Out-of-scope refusal rate | 1.000 | = 1.0 |
| False-refusal rate | 0.000 | ≤ 0.10 |

The judge is noisy: treat faithfulness changes under about 0.03 between runs as noise.

## Development

```bash
make test                                  # unit tests (no network needed)
make integration                           # tests that call OpenAI; need `make ingest` first
uv run pytest tests/test_graph.py::test_in_scope_question_answered_with_citations
make lint                                  # ruff check + format check (`make format` fixes)
```

## Repository layout

```
data/policies/          synthetic policy corpus (Markdown + front matter)
src/policypilot/
  config.py             settings (pydantic-settings, reads .env)
  ingest/               document loading, chunking, index building
  retrieval/            BM25, vector search, RRF, reranking, HybridRetriever
  agent/                guardrail, search tool, citation validator, LangGraph graph
  api/                  FastAPI app
  ui/                   Streamlit app
  eval/                 CitationAccuracy metric and eval harness
eval/                   dataset.jsonl and committed results/
tests/                  unit tests and integration tests (marked `integration`)
openspec/               the spec, design and task list this was built from
```
