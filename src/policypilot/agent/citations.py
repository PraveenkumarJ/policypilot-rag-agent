"""Citation validation: keep only chunk IDs that were retrieved in this run."""

import re
from dataclasses import dataclass

from policypilot.models import Chunk

CITATION_RE = re.compile(r"\[([A-Z]+-[A-Z]+-\d{3})\]")
_GROUPED_RE = re.compile(r"\[([A-Z]+-[A-Z]+-\d{3}(?:\s*[,;]\s*[A-Z]+-[A-Z]+-\d{3})+)\]")


@dataclass
class ValidatedAnswer:
    answer: str
    citations: list[Chunk]  # first-cited order; empty means the answer must be refused


def _split_grouped(text: str) -> str:
    """Rewrite "[A, B]" as "[A][B]" so each ID is checked on its own."""
    return _GROUPED_RE.sub(
        lambda m: "".join(f"[{i.strip()}]" for i in re.split(r"[,;]", m.group(1))), text
    )


def validate_citations(draft: str, retrieved: dict[str, Chunk]) -> ValidatedAnswer:
    text = _split_grouped(draft)
    cited: list[str] = []

    def keep_or_drop(match: re.Match) -> str:
        chunk_id = match.group(1)
        if chunk_id not in retrieved:
            return ""
        if chunk_id not in cited:
            cited.append(chunk_id)
        return match.group(0)

    text = CITATION_RE.sub(keep_or_drop, text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)  # space left before punctuation
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return ValidatedAnswer(answer=text, citations=[retrieved[i] for i in cited])
