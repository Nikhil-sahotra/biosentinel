"""Layer 3: document model and heading-aware chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    url: str = ""
    meta: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str
    url: str = ""

    def as_source(self) -> str:
        """How a chunk is shown to the model: delimited, attributed, clearly data."""
        header = (
            f'<source id="{self.id}" title="{_attr(self.title)}" section="{_attr(self.section)}"'
        )
        if self.url:
            header += f' url="{_attr(self.url)}"'
        return f"{header}>\n{self.text}\n</source>"


def _attr(s: str) -> str:
    return s.replace('"', "'").replace("<", "(").replace(">", ")")


def chunk_id(doc_id: str, section: str, text: str) -> str:
    """Stable, content-addressed id: same text → same id across re-ingests."""
    return "c" + hashlib.sha256(f"{doc_id}\x00{section}\x00{text}".encode()).hexdigest()[:8]


def chunk_document(doc: Document, max_chars: int = 1800, overlap_chars: int = 200) -> list[Chunk]:
    """Split on markdown headings first, then pack paragraphs up to `max_chars`.

    ~1800 chars ≈ 450 tokens. Paragraphs are never split unless a single paragraph is
    longer than `max_chars`, in which case it is windowed with overlap.
    """
    if overlap_chars >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    chunks: list[Chunk] = []
    for section, body in _sections(doc.text):
        for piece in _pack(body, max_chars, overlap_chars):
            chunks.append(
                Chunk(
                    chunk_id(doc.doc_id, section, piece),
                    doc.doc_id,
                    doc.title,
                    section,
                    piece,
                    doc.url,
                )
            )
    # de-duplicate identical chunks (same id) while keeping order
    seen: set[str] = set()
    return [c for c in chunks if not (c.id in seen or seen.add(c.id))]


def _sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    path: list[str] = []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            sections.append((" > ".join(path), []))
        else:
            sections[-1][1].append(line)
    return [
        (name, "\n".join(lines).strip()) for name, lines in sections if "\n".join(lines).strip()
    ]


def _pack(body: str, max_chars: int, overlap: int) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    out: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > max_chars:
            if buf:
                out.append(buf)
                buf = ""
            step = max_chars - overlap
            out.extend(p[i : i + max_chars] for i in range(0, len(p) - overlap, step))
            continue
        candidate = f"{buf}\n\n{p}" if buf else p
        if len(candidate) > max_chars:
            out.append(buf)
            buf = p
        else:
            buf = candidate
    if buf:
        out.append(buf)
    return out
