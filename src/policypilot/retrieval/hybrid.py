"""Hybrid retrieval: BM25 + vector search -> RRF -> cross-encoder rerank."""

from collections.abc import Callable

from policypilot.config import Settings
from policypilot.ingest.chunking import read_chunks
from policypilot.models import Chunk, ScoredChunk
from policypilot.retrieval.fusion import reciprocal_rank_fusion
from policypilot.retrieval.keyword import BM25Index
from policypilot.retrieval.rerank import PairScorer, cross_encoder_scorer, rerank

SearchFn = Callable[[str, int], list[str]]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        vector_search: SearchFn,
        scorer: PairScorer,
        *,
        bm25_k: int = 20,
        vector_k: int = 20,
        rrf_k: int = 60,
        rerank_candidates: int = 20,
        top_n: int = 5,
    ):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.vector_search = vector_search
        self.scorer = scorer
        self.bm25_k, self.vector_k, self.rrf_k = bm25_k, vector_k, rrf_k
        self.rerank_candidates, self.top_n = rerank_candidates, top_n

    @classmethod
    def from_settings(cls, settings: Settings) -> "HybridRetriever":
        """Load from the ingested indexes. Raises FileNotFoundError or ValueError if
        ingestion has not run."""
        from policypilot.retrieval.vector import VectorIndex

        chunks = read_chunks(settings.chunks_path)
        vector = VectorIndex(settings)
        if not chunks or vector.count() != len(chunks):
            raise ValueError("indexes are empty or out of sync; run `make ingest`")
        return cls(
            chunks,
            vector.search,
            cross_encoder_scorer(settings.reranker_model),
            bm25_k=settings.bm25_k,
            vector_k=settings.vector_k,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
            top_n=settings.rerank_top_n,
        )

    def search(self, query: str) -> list[ScoredChunk]:
        keyword_ids = self.bm25.search(query, self.bm25_k)
        vector_ids = [i for i in self.vector_search(query, self.vector_k) if i in self.chunks]
        fused = reciprocal_rank_fusion([keyword_ids, vector_ids], k=self.rrf_k)
        candidates = [self.chunks[i] for i, _ in fused[: self.rerank_candidates]]
        return rerank(query, candidates, self.top_n, self.scorer)
