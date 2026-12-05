import pytest
from deepeval.test_case import LLMTestCase

from policypilot.eval.metrics import CitationAccuracy, citation_scores


def _case(cited, gold, refused=False):
    return LLMTestCase(
        input="q",
        actual_output="a",
        metadata={"cited_ids": cited, "gold_ids": gold, "refused": refused},
    )


def test_spec_example_half_precision_half_recall():
    # Cites two chunks, one of which is among two gold chunks.
    m = CitationAccuracy()
    assert m.measure(_case(["POL-A-001", "POL-B-001"], ["POL-A-001", "POL-C-001"])) == 0.5
    assert (m.precision, m.recall) == (0.5, 0.5)


def test_perfect_and_zero():
    assert citation_scores(["A"], ["A"]) == (1.0, 1.0, 1.0)
    assert citation_scores(["B"], ["A"]) == (0.0, 0.0, 0.0)
    assert citation_scores([], ["A"]) == (0.0, 0.0, 0.0)


def test_asymmetric_f1():
    p, r, f1 = citation_scores(["A"], ["A", "B", "C"])
    assert (p, r) == (1.0, pytest.approx(1 / 3))
    assert f1 == pytest.approx(0.5)


def test_duplicate_citations_counted_once():
    assert citation_scores(["A", "A"], ["A"]) == (1.0, 1.0, 1.0)


def test_refused_answerable_scores_zero():
    m = CitationAccuracy()
    assert m.measure(_case(["A"], ["A"], refused=True)) == 0.0
    assert not m.is_successful()
