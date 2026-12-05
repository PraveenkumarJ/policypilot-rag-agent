"""Cross-encoder reranking with a local model (no extra API credentials)."""

from collections.abc import Callable, Sequence

from policypilot.models import Chunk, ScoredChunk

# Scores (query, passage) pairs; higher means more relevant.
PairScorer = Callable[[list[tuple[str, str]]], Sequence[float]]


def cross_encoder_scorer(model_name: str) -> PairScorer:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    return lambda pairs: [float(s) for s in model.predict(pairs)]


def rerank(query: str, chunks: list[Chunk], top_n: int, scorer: PairScorer) -> list[ScoredChunk]:
    if not chunks:
        return []
    scores = scorer([(query, c.index_text) for c in chunks])
    scored = [ScoredChunk(chunk=c, score=s) for c, s in zip(chunks, scores, strict=True)]
    return sorted(scored, key=lambda sc: -sc.score)[:top_n]
