"""Held-out probes used to calibrate RELEVANCE_THRESHOLD (kept separate from eval/dataset.jsonl)."""

import pytest

from policypilot.config import get_settings

IN_CORPUS = [
    "How much does a stop payment request cost?",
    "What ID do I need to open an account?",
    "How many free withdrawals do I get from savings each month?",
    "When does the bank call me back before sending a wire?",
    "What happens to my savings account if I don't use it for two years?",
    "Can a teenager open a checking account?",
    "Is there a fee if I close my account soon after opening?",
    "How do I block a merchant from charging my card again?",
]
MISSING_FROM_CORPUS = [
    "How do I rent a safe deposit box?",
    "Can I buy bitcoin through my account?",
    "Does the bank offer auto loans?",
    "How do I order foreign currency before a trip?",
    "What are the requirements for a small business loan?",
    "Do you offer student loan refinancing?",
]


@pytest.fixture(scope="module")
def retriever():
    from policypilot.retrieval.hybrid import HybridRetriever

    return HybridRetriever.from_settings(get_settings())


@pytest.mark.integration
@pytest.mark.parametrize("question", IN_CORPUS)
def test_in_corpus_probes_clear_threshold(retriever, question):
    assert retriever.search(question)[0].score >= get_settings().relevance_threshold


@pytest.mark.integration
@pytest.mark.parametrize("question", MISSING_FROM_CORPUS)
def test_missing_topic_probes_fall_below_threshold(retriever, question):
    assert retriever.search(question)[0].score < get_settings().relevance_threshold
