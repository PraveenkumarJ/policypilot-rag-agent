"""Reciprocal rank fusion (RRF)."""


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked ID lists: each ID scores sum(1 / (k + rank)) over the lists it is in,
    with 1-based ranks. Returns (id, score) pairs by descending score; ties keep the
    order in which IDs were first seen."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])
