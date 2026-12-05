"""In-memory BM25 keyword search, rebuilt from `chunks.jsonl` at startup."""

import re

from rank_bm25 import BM25Okapi

from policypilot.models import Chunk

# Keeps codes such as "OD-610" or "2.10" together as one token.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks])

    def search(self, query: str, k: int) -> list[str]:
        """Return up to k chunk IDs by descending BM25 score; chunks with no matching
        term are left out rather than padding the ranking."""
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self.chunks)), key=lambda i: (-scores[i], i))
        return [self.chunks[i].chunk_id for i in order[:k] if scores[i] > 0]
