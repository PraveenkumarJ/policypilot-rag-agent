from policypilot.agent.citations import validate_citations
from policypilot.agent.search import NO_RELEVANT_POLICY, search_policies
from policypilot.models import ScoredChunk
from tests.fakes import StubRetriever, chunk

RETRIEVED = {c.chunk_id: c for c in (chunk("POL-OVD-002"), chunk("POL-FEE-005"))}


# --- search_policies (5.1) ---


def test_search_formats_chunks_and_returns_evidence():
    c1, c2 = chunk("POL-OVD-002", "Fee is $29."), chunk("POL-OVD-003", "No NSF fee.")
    r = StubRetriever([ScoredChunk(chunk=c1, score=5.0), ScoredChunk(chunk=c2, score=-7.0)])
    text, chunks = search_policies("overdraft fee", r, threshold=-5.0)
    assert r.queries == ["overdraft fee"]
    assert (
        text
        == "[POL-OVD-002] (Title › Sec)\nFee is $29.\n\n[POL-OVD-003] (Title › Sec)\nNo NSF fee."
    )
    assert chunks == [c1, c2]


def test_search_below_threshold_returns_no_relevant_policy():
    r = StubRetriever([ScoredChunk(chunk=chunk("POL-OVD-002"), score=-6.0)])
    assert search_policies("mortgages", r, threshold=-5.0) == (NO_RELEVANT_POLICY, [])
    assert search_policies("x", StubRetriever([]), threshold=-5.0) == (NO_RELEVANT_POLICY, [])


# --- validate_citations (5.2) ---


def test_valid_citations_kept_in_first_cited_order():
    v = validate_citations(
        "Fee is $29 [POL-FEE-005]. Max 3 a day [POL-OVD-002][POL-FEE-005].", RETRIEVED
    )
    assert v.answer == "Fee is $29 [POL-FEE-005]. Max 3 a day [POL-OVD-002][POL-FEE-005]."
    assert [c.chunk_id for c in v.citations] == ["POL-FEE-005", "POL-OVD-002"]


def test_hallucinated_citation_removed():
    v = validate_citations("Fee is $29 [POL-OVD-002]. Also [POL-XYZ-999].", RETRIEVED)
    assert "POL-XYZ-999" not in v.answer
    assert v.answer == "Fee is $29 [POL-OVD-002]. Also."
    assert [c.chunk_id for c in v.citations] == ["POL-OVD-002"]


def test_mixed_grouped_citation_split_and_filtered():
    v = validate_citations("Fee is $29 [POL-OVD-002, POL-ABC-001].", RETRIEVED)
    assert v.answer == "Fee is $29 [POL-OVD-002]."
    assert [c.chunk_id for c in v.citations] == ["POL-OVD-002"]


def test_only_invalid_or_no_citations_yields_empty_list():
    assert validate_citations("Fee is $29 [POL-ABC-001].", RETRIEVED).citations == []
    assert validate_citations("The policies do not cover this.", RETRIEVED).citations == []
