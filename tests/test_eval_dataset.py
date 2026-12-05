import json

from policypilot.config import get_settings
from policypilot.ingest.chunking import chunk_documents
from policypilot.ingest.documents import load_documents

S = get_settings()
ENTRIES = [
    json.loads(line) for line in S.eval_dataset_path.read_text().splitlines() if line.strip()
]


def test_dataset_shape():
    assert len(ENTRIES) == 30
    assert len({e["id"] for e in ENTRIES}) == 30
    cats = [e["category"] for e in ENTRIES]
    assert set(cats) <= {"answerable", "out_of_scope"}
    assert cats.count("answerable") >= 22
    assert cats.count("out_of_scope") >= 5
    for e in ENTRIES:
        assert e["question"].strip()
        if e["category"] == "answerable":
            assert e["reference_answer"].strip()
            assert len(e["gold_chunk_ids"]) >= 1


def test_gold_chunk_ids_exist():
    # Built from the corpus in memory, so this needs no ingestion and fails as soon as a
    # policy edit renumbers chunks.
    ids = {
        c.chunk_id
        for c in chunk_documents(load_documents(S.policies_dir), S.chunk_size, S.chunk_overlap)
    }
    missing = {g for e in ENTRIES for g in e.get("gold_chunk_ids", []) if g not in ids}
    assert not missing
