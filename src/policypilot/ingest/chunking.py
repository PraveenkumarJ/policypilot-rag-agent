"""Heading-aware, deterministic chunking with stable `{doc_id}-{NNN}` chunk IDs."""

import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from policypilot.ingest.documents import SYNTHETIC_BANNER, PolicyDocument
from policypilot.models import Chunk

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def split_sections(doc: PolicyDocument) -> list[tuple[str, str]]:
    """Split a document body into (section heading, section text) pairs.

    The synthetic banner and headings with no body of their own (such as the
    document's H1 title) produce no section.
    """
    sections: list[tuple[str, str]] = []
    heading = doc.title
    lines: list[str] = []

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append((heading, text))

    for line in doc.body.splitlines():
        if SYNTHETIC_BANNER in line:
            continue
        match = HEADING_RE.match(line)
        if match:
            flush()
            heading, lines = match.group(2), []
        else:
            lines.append(line)
    flush()
    return sections


def chunk_document(doc: PolicyDocument, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Chunk] = []
    for section, text in split_sections(doc):
        for piece in splitter.split_text(text):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-{len(chunks) + 1:03d}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section=section,
                    text=piece,
                )
            )
    return chunks


def chunk_documents(
    docs: list[PolicyDocument], chunk_size: int = 800, chunk_overlap: int = 100
) -> list[Chunk]:
    return [c for doc in docs for c in chunk_document(doc, chunk_size, chunk_overlap)]


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]
