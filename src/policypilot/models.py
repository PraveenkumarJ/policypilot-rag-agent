"""Data models shared across ingestion, retrieval, the agent, the API and evaluation."""

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str

    @property
    def index_text(self) -> str:
        """Text used for BM25, embeddings and reranking: title and section give the
        section body context it would otherwise lack."""
        return f"{self.doc_title} — {self.section}\n{self.text}"


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


RefusalReason = Literal["out_of_scope", "not_covered"]


class AgentResult(BaseModel):
    """The agent's final output: an answer with citations, or a structured refusal."""

    answer: str
    citations: list[Chunk] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: RefusalReason | None = None
