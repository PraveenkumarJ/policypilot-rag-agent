"""Checks that the policy corpus is well-formed and synthetic-only."""

import re

import pytest

from policypilot.config import get_settings
from policypilot.ingest.documents import SYNTHETIC_BANNER, load_documents

DOCS = load_documents(get_settings().policies_dir)
DOC_ID_RE = re.compile(r"^[A-Z]+-[A-Z]+$")  # chunk IDs append -NNN to match the citation regex

PII_PATTERNS = {
    "card number": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "SSN-like number": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email address": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
}
ALLOWED_EMAIL_DOMAIN = re.compile(r"@[\w.-]*\.example$")


def test_corpus_has_at_least_eight_documents():
    assert len(DOCS) >= 8


def test_doc_ids_unique_and_well_formed():
    ids = [d.doc_id for d in DOCS]
    assert len(ids) == len(set(ids))
    assert all(DOC_ID_RE.match(i) for i in ids), ids


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.path.name)
def test_document_starts_with_synthetic_banner(doc):
    assert doc.title
    first_line = doc.body.splitlines()[0]
    assert SYNTHETIC_BANNER in first_line


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.path.name)
def test_no_pii_patterns(doc):
    text = doc.path.read_text(encoding="utf-8")
    for label, pattern in PII_PATTERNS.items():
        for match in pattern.finditer(text):
            if label == "email address" and ALLOWED_EMAIL_DOMAIN.search(match.group()):
                continue
            pytest.fail(f"{doc.path.name}: possible {label}: {match.group()!r}")
