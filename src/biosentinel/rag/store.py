"""Vector store interface + in-memory implementation (numpy, exact cosine).

Exact search over a few hundred thousand chunks is fast enough for this corpus. For larger
corpora or multi-replica deployments, implement `VectorStore` on pgvector — the retriever
doesn't change.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from biosentinel.rag.chunking import Chunk


class VectorStore(Protocol):
    @property
    def version(self) -> str: ...

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...

    def get(self, chunk_id: str) -> Chunk | None: ...


class InMemoryVectorStore:
    def __init__(self, embedder_name: str) -> None:
        self.embedder_name = embedder_name
        self._chunks: list[Chunk] = []
        self._by_id: dict[str, int] = {}
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def version(self) -> str:
        """Changes whenever the content or the embedder changes (goes into cache keys)."""
        h = hashlib.sha256(self.embedder_name.encode())
        for c in self._chunks:
            h.update(c.id.encode())
        return h.hexdigest()[:12]

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        new_rows = []
        for c, v in zip(chunks, vectors, strict=True):
            if c.id in self._by_id:
                continue  # idempotent re-ingest
            self._by_id[c.id] = len(self._chunks)
            self._chunks.append(c)
            new_rows.append(v)
        if new_rows:
            block = np.asarray(new_rows, dtype=np.float32)
            self._matrix = block if self._matrix is None else np.vstack([self._matrix, block])

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self._matrix is None or k <= 0:
            return []
        scores = self._matrix @ vector.astype(np.float32).ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._chunks[i], float(scores[i])) for i in top]

    def get(self, chunk_id: str) -> Chunk | None:
        i = self._by_id.get(chunk_id)
        return None if i is None else self._chunks[i]

    # ---------------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.save(p / "vectors.npy", self._matrix if self._matrix is not None else np.zeros((0, 0)))
        meta = {"embedder": self.embedder_name, "chunks": [asdict(c) for c in self._chunks]}
        (p / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> InMemoryVectorStore:
        p = Path(path)
        meta = json.loads((p / "chunks.json").read_text(encoding="utf-8"))
        store = cls(meta["embedder"])
        chunks = [Chunk(**c) for c in meta["chunks"]]
        if chunks:
            # allow_pickle=False: never execute code from an index file
            store.add(chunks, np.load(p / "vectors.npy", allow_pickle=False))
        return store
