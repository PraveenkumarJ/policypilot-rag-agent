# Proposal

## Why

Bank staff and customers often need quick, trustworthy answers to policy questions (fees, disputes, KYC, wire limits), and a general chatbot will make up policy details. PolicyPilot is a portfolio-grade RAG agent that answers only from a known policy corpus, cites the exact chunks it used, refuses anything out of scope, and measures how faithful its answers are. The repository is empty today, so this change builds the whole system from scratch.

## What Changes

- Add a corpus of **synthetic** banking policy documents for a clearly fictional bank, plus an ingestion pipeline that splits them into chunks with stable, human-readable chunk IDs. The corpus contains no real customer or institution data.
- Add hybrid retrieval: BM25 keyword search and vector search, fused with reciprocal rank fusion (RRF), then reranked before the results reach the model.
- Add a tool-calling agent loop that searches the corpus, writes answers grounded only in retrieved chunks, and cites chunk IDs inline. Citations that don't match retrieved chunks are rejected.
- Add a scope guardrail that refuses non-banking-policy questions, and questions the corpus can't answer, with a clear refusal instead of a guess.
- Add an HTTP API for asking questions and a web chat UI that shows answers with expandable citations.
- Add a 30-question evaluation set and harness that scores faithfulness and citation accuracy, with a trace of every agent run.
- Add a README with an architecture diagram, run instructions that take three commands, and the measured evaluation numbers.

## Capabilities

### New Capabilities
- `policy-corpus`: the synthetic policy documents and their ingestion into chunks with stable IDs and metadata.
- `hybrid-retrieval`: keyword plus vector search, rank fusion and reranking over the chunked corpus.
- `policy-qa-agent`: the agent loop that answers questions only from retrieved chunks, with validated chunk-ID citations and run tracing.
- `scope-guardrail`: detecting out-of-scope or unanswerable questions and refusing them.
- `qa-api`: the HTTP interface for asking questions and checking service health.
- `chat-ui`: the browser chat interface over the API.
- `answer-evaluation`: the 30-question evaluation set and the harness that scores faithfulness, citation accuracy and refusal correctness.

### Modified Capabilities
<!-- None: no existing specs. -->

## Impact

- **Code:** a new Python package (`src/policypilot/`) covering ingestion, retrieval, agent, API, UI and evaluation, plus `data/policies/`, `eval/`, `tests/`, a `Makefile`, `pyproject.toml` and a README. `CLAUDE.md` will be updated with real commands.
- **Dependencies:** LangChain, LangGraph, langchain-openai, Chroma, rank-bm25, sentence-transformers (local cross-encoder reranker), FastAPI/uvicorn, Streamlit, DeepEval, LangSmith.
- **External services:** OpenAI API (`gpt-4o-mini` for chat, guardrail and eval judge; `text-embedding-3-small` for embeddings). LangSmith is optional, for tracing. An `OPENAI_API_KEY` is required at runtime.
- **Data:** synthetic data only. The vector store and processed chunks are build outputs that stay out of version control.
