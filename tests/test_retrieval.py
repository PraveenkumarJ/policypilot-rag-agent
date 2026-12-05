import pytest

from policypilot.config import get_settings
from policypilot.ingest.chunking import chunk_documents
from policypilot.ingest.documents import load_documents
from policypilot.models import Chunk
from policypilot.retrieval.fusion import reciprocal_rank_fusion
from policypilot.retrieval.hybrid import HybridRetriever
from policypilot.retrieval.keyword import BM25Index, tokenize
from policypilot.retrieval.rerank import rerank


def _chunk(cid: str, text: str = "") -> Chunk:
    return Chunk(chunk_id=cid, doc_id="POL-TST", doc_title="T", section="S", text=text or cid)


# --- RRF (3.2) ---


def test_rrf_hand_computed_scores_and_order():
    # "mid" is rank 3 in both lists; "top" is rank 1 in only one list.
    fused = dict(reciprocal_rank_fusion([["top", "a", "mid"], ["b", "c", "mid"]], k=60))
    assert fused["mid"] == pytest.approx(2 / 63)  # 0.031746
    assert fused["top"] == pytest.approx(1 / 61)  # 0.016393
    assert fused["b"] == pytest.approx(1 / 61)
    assert fused["a"] == fused["c"] == pytest.approx(1 / 62)
    order = [i for i, _ in reciprocal_rank_fusion([["top", "a", "mid"], ["b", "c", "mid"]], k=60)]
    assert order == ["mid", "top", "b", "a", "c"]


def test_rrf_merges_duplicates_and_respects_k():
    fused = reciprocal_rank_fusion([["x", "y"], ["y", "x"]], k=1)
    assert [i for i, _ in fused] == ["x", "y"]  # tie on score keeps first-seen order
    assert len(fused) == 2
    assert fused[0][1] == pytest.approx(1 / 2 + 1 / 3)


def test_rrf_empty():
    assert reciprocal_rank_fusion([[], []]) == []


# --- Rerank (3.3) ---


def test_rerank_orders_by_score_and_truncates():
    chunks = [_chunk(f"POL-TST-00{i}", text=f"t{i}") for i in range(1, 5)]
    fake_scores = {"t1": 0.1, "t2": 3.0, "t3": -1.0, "t4": 2.0}
    scorer = lambda pairs: [fake_scores[p.split("\n")[-1]] for _, p in pairs]  # noqa: E731
    out = rerank("q", chunks, top_n=2, scorer=scorer)
    assert [sc.chunk.chunk_id for sc in out] == ["POL-TST-002", "POL-TST-004"]
    assert [sc.score for sc in out] == [3.0, 2.0]
    assert rerank("q", [], top_n=5, scorer=scorer) == []


# --- BM25 (3.1) ---


def test_tokenizer_keeps_codes_together():
    assert tokenize("Fee code OD-620, rate 2.10%") == ["fee", "code", "od-620", "rate", "2.10"]


def test_bm25_finds_exact_fee_code():
    s = get_settings()
    chunks = chunk_documents(load_documents(s.policies_dir), s.chunk_size, s.chunk_overlap)
    ids = BM25Index(chunks).search("What is fee code OD-620?", k=20)
    assert ids[0] == "POL-OVD-006"
    assert len(ids) <= 20


# --- Hybrid composition with stubs ---


def test_hybrid_composes_bm25_vector_rrf_and_rerank():
    chunks = [_chunk("POL-TST-001", "alpha"), _chunk("POL-TST-002", "beta"), _chunk("POL-TST-003")]
    seen = {}

    def vector_search(q, k):
        seen["k"] = k
        return ["POL-TST-002", "UNKNOWN-ID-999"]  # unknown IDs are ignored

    scorer = lambda pairs: [len(p) for _, p in pairs]  # noqa: E731
    r = HybridRetriever(chunks, vector_search, scorer, vector_k=7, top_n=5)
    out = r.search("alpha")
    assert seen["k"] == 7
    assert {sc.chunk.chunk_id for sc in out} == {"POL-TST-001", "POL-TST-002"}


# --- Integration: real indexes and models ---


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever.from_settings(get_settings())


@pytest.mark.integration
def test_vector_search_finds_paraphrase():
    from policypilot.retrieval.vector import VectorIndex

    ids = VectorIndex(get_settings()).search(
        "What extra charge applies if my checking stays in the red for a whole week?", k=20
    )
    assert "POL-OVD-006" in ids[:3]


@pytest.mark.integration
def test_reranker_needs_only_openai_key(monkeypatch):
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "COHERE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    from policypilot.retrieval.rerank import cross_encoder_scorer

    scorer = cross_encoder_scorer(get_settings().reranker_model)
    good, bad = scorer(
        [
            ("overdraft fee", "The overdraft fee is $29 per item."),
            ("overdraft fee", "Interest is credited monthly."),
        ]
    )
    assert good > bad


@pytest.mark.integration
def test_hybrid_search_returns_top5_scored_with_metadata(retriever):
    out = retriever.search("How long do I have to dispute a debit card charge?")
    assert 0 < len(out) <= 5
    assert [sc.score for sc in out] == sorted((sc.score for sc in out), reverse=True)
    assert out[0].chunk.chunk_id == "POL-DSP-003"
    for sc in out:
        c = sc.chunk
        assert c.chunk_id and c.doc_id and c.doc_title and c.section and c.text
