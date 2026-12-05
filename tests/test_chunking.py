import re
from pathlib import Path

from policypilot.config import get_settings
from policypilot.ingest.chunking import (
    chunk_document,
    chunk_documents,
    read_chunks,
    split_sections,
    write_chunks,
)
from policypilot.ingest.documents import PolicyDocument, load_documents

CITATION_RE = re.compile(r"^[A-Z]+-[A-Z]+-\d{3}$")


def _corpus_chunks():
    s = get_settings()
    return chunk_documents(load_documents(s.policies_dir), s.chunk_size, s.chunk_overlap)


def _doc(body: str) -> PolicyDocument:
    return PolicyDocument(doc_id="POL-TST", title="Test Policy", body=body, path=Path("t.md"))


def test_chunk_ids_unique_and_citable():
    chunks = _corpus_chunks()
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(CITATION_RE.match(i) for i in ids)


def test_chunking_is_deterministic_across_runs(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_chunks(_corpus_chunks(), a)
    write_chunks(_corpus_chunks(), b)
    assert a.read_bytes() == b.read_bytes()
    assert read_chunks(a) == _corpus_chunks()


def test_every_chunk_has_metadata():
    for c in _corpus_chunks():
        assert c.chunk_id and c.doc_id and c.doc_title and c.section and c.text
        assert c.chunk_id.startswith(c.doc_id + "-")


def test_sections_split_on_headings_and_skip_banner():
    body = (
        "> **SYNTHETIC — demonstration only.** banner\n\n# Test Policy\n\n"
        "## Alpha\n\nalpha text\n\n## Beta\n\nbeta text\n"
    )
    assert split_sections(_doc(body)) == [("Alpha", "alpha text"), ("Beta", "beta text")]


def test_long_section_split_with_sequential_ids_in_one_section():
    body = "## Long\n\n" + "\n\n".join(f"Sentence number {i} " * 8 for i in range(20))
    chunks = chunk_document(_doc(body), chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert [c.chunk_id for c in chunks] == [f"POL-TST-{i:03d}" for i in range(1, len(chunks) + 1)]
    assert {c.section for c in chunks} == {"Long"}
    assert all(len(c.text) <= 200 for c in chunks)
