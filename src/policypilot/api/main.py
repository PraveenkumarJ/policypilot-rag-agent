"""FastAPI app: POST /ask and GET /health.

The graph and retriever are built once at startup. If the indexes are missing (or the
agent cannot be built), the app still starts and both endpoints return 503.
"""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import chromadb.errors
import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from policypilot.config import get_settings
from policypilot.models import AgentResult, Chunk, RefusalReason

logger = logging.getLogger(__name__)

INGESTION_NEEDED = "Indexes are not loaded: ingestion needed. Run `make ingest` and restart."
INDEXES_CHANGED = "The indexes were rebuilt after the API started. Restart the API (`make up`)."
PROVIDER_ERROR = "The language model provider failed to respond. Please try again later."


@dataclass
class Resources:
    ask: Callable[[str], AgentResult]
    chunk_count: int


Loader = Callable[[], Resources]


def load_agent() -> Resources:
    from policypilot.agent.factory import build_policy_agent
    from policypilot.agent.graph import run_graph
    from policypilot.retrieval.hybrid import HybridRetriever

    settings = get_settings()
    retriever = HybridRetriever.from_settings(settings)
    graph = build_policy_agent(settings, retriever)
    return Resources(ask=lambda q: run_graph(graph, q).result, chunk_count=len(retriever.chunks))


class AskRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def check_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        limit = get_settings().max_question_length
        if len(value) > limit:
            raise ValueError(f"question must be at most {limit} characters")
        return value.strip()


class AskResponse(BaseModel):
    answer: str
    citations: list[Chunk]
    refused: bool
    refusal_reason: RefusalReason | None


class HealthResponse(BaseModel):
    status: str
    chunks: int


def create_app(loader: Loader = load_agent) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.resources = loader()
        except Exception:
            logger.exception("Could not load indexes/agent; serving 503 until restarted")
            app.state.resources = None
        yield

    app = FastAPI(title="PolicyPilot", lifespan=lifespan)

    def resources(request: Request) -> Resources:
        res = request.app.state.resources
        if res is None:
            raise HTTPException(status_code=503, detail=INGESTION_NEEDED)
        return res

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        res = request.app.state.resources
        if res is None:
            return JSONResponse(
                status_code=503, content={"status": "unavailable", "detail": INGESTION_NEEDED}
            )
        return HealthResponse(status="ok", chunks=res.chunk_count)

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        res = resources(request)
        try:
            result = res.ask(body.question)
        except chromadb.errors.NotFoundError:
            # `make ingest` recreated the collection under a running API.
            logger.exception("Chroma collection missing")
            raise HTTPException(status_code=503, detail=INDEXES_CHANGED) from None
        except openai.OpenAIError:
            logger.exception("OpenAI request failed")
            raise HTTPException(status_code=502, detail=PROVIDER_ERROR) from None
        return AskResponse(**result.model_dump())

    return app


app = create_app()
