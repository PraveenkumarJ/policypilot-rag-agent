"""The `search_policies` tool: hybrid retrieval plus the post-retrieval relevance gate."""

from typing import Protocol

from langchain_core.tools import tool
from langsmith import traceable

from policypilot.models import Chunk, ScoredChunk

NO_RELEVANT_POLICY = (
    "No relevant policy found for this query. The bank's policies may not cover this topic."
)


class Retriever(Protocol):
    def search(self, query: str) -> list[ScoredChunk]: ...


def format_chunk(chunk: Chunk) -> str:
    return f"[{chunk.chunk_id}] ({chunk.doc_title} › {chunk.section})\n{chunk.text}"


@traceable(name="search_policies", run_type="retriever")
def search_policies(query: str, retriever: Retriever, threshold: float) -> tuple[str, list[Chunk]]:
    """Run retrieval and return (tool message text, chunks to add to the run's evidence).

    When the best rerank score is below `threshold`, no evidence is returned."""
    results = retriever.search(query)
    if not results or results[0].score < threshold:
        return NO_RELEVANT_POLICY, []
    chunks = [sc.chunk for sc in results]
    return "\n\n".join(format_chunk(c) for c in chunks), chunks


@tool("search_policies")
def search_policies_schema(query: str) -> str:
    """Search PolicyPilot Demo Bank's policy documents. Returns the most relevant policy
    chunks, each starting with its [CHUNK_ID]. Use a focused query about one topic; call
    again with a different query if the first results do not answer the question."""
    raise NotImplementedError("executed by the graph's tools node")
