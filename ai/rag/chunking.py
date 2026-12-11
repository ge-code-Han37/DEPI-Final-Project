"""Paragraph-aware chunking.

The prototype cut raw character windows (`text[start:start+1000]`), which
splits words and sentences and starts chunks mid-sentence. Here chunks break on
paragraph and sentence boundaries, keep a sentence of overlap, and carry the
source metadata needed for citations.
"""

import re
from dataclasses import dataclass, asdict

_SENTENCE = re.compile(r"(?<=[.!?؟])\s+|\n+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    page: int | None
    doc_type: str
    text: str

    def as_dict(self):
        return asdict(self)

    @property
    def citation(self):
        where = f", p. {self.page}" if self.page else ""
        return f"{self.source}{where}"


def split_sentences(text):
    return [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]


def chunk_text(text, chunk_chars=1100, overlap_chars=180, min_chars=200):
    """Pack sentences into chunks of about `chunk_chars`, with sentence overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units = []
    for para in paragraphs:
        if len(para) <= chunk_chars:
            units.append(para)
        else:
            units.extend(split_sentences(para))

    chunks, current = [], ""
    for unit in units:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
        # Carry the tail of the previous chunk for context continuity.
        tail = ""
        if current and overlap_chars > 0:
            tail = current[-overlap_chars:]
            cut = tail.find(" ")
            tail = tail[cut + 1:] if 0 <= cut < len(tail) - 1 else tail

        # A single oversized sentence is hard-split as a last resort.
        if len(unit) > chunk_chars:
            if tail:
                chunks.append(tail)
                tail = ""
            step = max(chunk_chars - overlap_chars, 200)
            for start in range(0, len(unit), step):
                piece = unit[start:start + chunk_chars].strip()
                if piece:
                    chunks.append(piece)
            current = ""
        else:
            current = f"{tail} {unit}".strip() if tail else unit

    if current:
        chunks.append(current)

    return [c for c in (c.strip() for c in chunks) if len(c) >= min_chars]


def build_chunks(pages, chunk_chars=1100, overlap_chars=180, min_chars=200):
    """Pages -> Chunks, with a stable id and source metadata on each chunk."""
    chunks = []
    for page in pages:
        if len(page.text) < min_chars:
            continue
        for i, text in enumerate(
            chunk_text(page.text, chunk_chars, overlap_chars, min_chars)
        ):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}-{page.page or 0}-{i:03d}",
                    doc_id=page.doc_id,
                    title=page.title,
                    source=page.source,
                    page=page.page,
                    doc_type=page.doc_type,
                    text=text,
                )
            )
    return chunks
