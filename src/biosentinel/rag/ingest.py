"""Build the index from a folder of markdown/text documents.

Each file may start with a front-matter block:

    ---
    title: Fresh mango fruit from India
    url: https://bicon.agriculture.gov.au/...
    ---

Usage: biosentinel-ingest data/corpus data/index
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from biosentinel.rag.chunking import Document, chunk_document
from biosentinel.rag.embeddings import Embedder, HashingEmbedder
from biosentinel.rag.store import InMemoryVectorStore

_FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def load_documents(folder: str | Path) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8")
        meta: dict[str, str] = {}
        m = _FRONT.match(raw)
        if m:
            for line in m.group(1).splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip()
            raw = raw[m.end() :]
        docs.append(
            Document(
                doc_id=path.stem,
                title=meta.get("title", path.stem),
                text=raw,
                url=meta.get("url", ""),
                meta=meta,
            )
        )
    return docs


def build_index(docs: list[Document], embedder: Embedder) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embedder.name)
    chunks = [c for d in docs for c in chunk_document(d)]
    if chunks:
        store.add(chunks, embedder.embed([f"{c.title}\n{c.section}\n{c.text}" for c in chunks]))
    return store


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus")
    ap.add_argument("index")
    args = ap.parse_args(argv)
    docs = load_documents(args.corpus)
    store = build_index(docs, HashingEmbedder())
    store.save(args.index)
    print(f"indexed {len(docs)} documents, {len(store)} chunks → {args.index} (v{store.version})")


if __name__ == "__main__":  # pragma: no cover
    main()
