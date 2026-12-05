"""Loading policy documents (YAML front matter + Markdown body) from disk."""

from dataclasses import dataclass
from pathlib import Path

import yaml

SYNTHETIC_BANNER = "**SYNTHETIC — demonstration only.**"


@dataclass(frozen=True)
class PolicyDocument:
    doc_id: str
    title: str
    body: str
    path: Path


def parse_document(path: Path) -> PolicyDocument:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{path.name}: missing YAML front matter")
    _, front, body = text.split("---\n", 2)
    meta = yaml.safe_load(front) or {}
    for key in ("doc_id", "title"):
        if not meta.get(key):
            raise ValueError(f"{path.name}: front matter is missing '{key}'")
    return PolicyDocument(doc_id=meta["doc_id"], title=meta["title"], body=body.strip(), path=path)


def load_documents(policies_dir: Path) -> list[PolicyDocument]:
    """Load every `*.md` policy, sorted by file name so ingestion order is deterministic."""
    return [parse_document(p) for p in sorted(policies_dir.glob("*.md"))]
