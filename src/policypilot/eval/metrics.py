"""Deterministic evaluation metrics."""

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


def citation_scores(cited: list[str], gold: list[str]) -> tuple[float, float, float]:
    """Precision (cited that are gold), recall (gold that are cited) and their F1."""
    cited_set, gold_set = set(cited), set(gold)
    hits = len(cited_set & gold_set)
    precision = hits / len(cited_set) if cited_set else 0.0
    recall = hits / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


class CitationAccuracy(BaseMetric):
    """F1 of cited vs gold chunk IDs. Reads `cited_ids`, `gold_ids` and `refused` from the
    test case metadata; a refused answerable question scores 0."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.include_reason = True
        self.async_mode = False
        self.strict_mode = False
        self.evaluation_model = None

    @property
    def __name__(self) -> str:
        return "Citation Accuracy"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        meta = test_case.metadata or {}
        if meta.get("refused"):
            self.precision = self.recall = self.score = 0.0
            self.reason = "Answerable question was refused."
        else:
            self.precision, self.recall, self.score = citation_scores(
                meta.get("cited_ids", []), meta.get("gold_ids", [])
            )
            self.reason = f"precision={self.precision:.2f} recall={self.recall:.2f}"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(getattr(self, "success", False))
