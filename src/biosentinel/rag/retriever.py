"""Layer 3: retrieval with a relevance floor."""

from __future__ import annotations

from dataclasses import dataclass

from biosentinel.rag.chunking import Chunk
from biosentinel.rag.embeddings import Embedder
from biosentinel.rag.store import VectorStore


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(
        self, embedder: Embedder, store: VectorStore, k: int = 5, min_score: float = 0.15
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.k = k
        self.min_score = min_score

    @property
    def index_version(self) -> str:
        return self.store.version

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        query = query.strip()
        if not query:
            return []
        vec = self.embedder.embed([query])[0]
        return [Hit(c, s) for c, s in self.store.search(vec, k or self.k) if s >= self.min_score]
