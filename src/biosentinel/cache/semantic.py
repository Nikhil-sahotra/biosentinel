"""Layer 10: semantic response cache.

Correctness rules (see docs/PLAN.md §2):
- Lookup happens AFTER input guardrails, never before.
- Scope = (role, prompt tag, index version): a role never sees another role's answer, and a
  prompt or corpus change invalidates everything automatically.
- The pipeline only stores first-turn, rules-only answers that passed citation checks.

In-memory and per-process; a Redis/pgvector implementation of the same interface is the
multi-replica upgrade.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from biosentinel.rag.embeddings import Embedder


@dataclass
class CacheEntry:
    question: str
    vector: np.ndarray
    answer: str
    citations: list[dict[str, Any]]
    created_at: float
    hits: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        threshold: float = 0.95,
        ttl_s: float = 86400,
        max_entries_per_scope: int = 2000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries_per_scope
        self._clock = clock
        self._scopes: dict[tuple[str, ...], OrderedDict[str, CacheEntry]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _norm(q: str) -> str:
        return " ".join(q.lower().split())

    def get(self, scope: tuple[str, ...], question: str) -> CacheEntry | None:
        q = self._norm(question)
        vec = self.embedder.embed([q])[0]
        now = self._clock()
        with self._lock:
            entries = self._scopes.get(scope)
            if not entries:
                return None
            exact = entries.get(q)
            if exact and now - exact.created_at < self.ttl_s:
                entries.move_to_end(q)
                exact.hits += 1
                return exact
            best, best_score = None, -1.0
            for key, e in list(entries.items()):
                if now - e.created_at >= self.ttl_s:
                    del entries[key]
                    continue
                score = float(e.vector @ vec)
                if score > best_score:
                    best, best_score = e, score
            if best is not None and best_score >= self.threshold:
                entries.move_to_end(self._norm(best.question))
                best.hits += 1
                return best
            return None

    def put(
        self,
        scope: tuple[str, ...],
        question: str,
        answer: str,
        citations: list[dict[str, Any]],
        **meta: Any,
    ) -> None:
        q = self._norm(question)
        vec = self.embedder.embed([q])[0]
        with self._lock:
            entries = self._scopes.setdefault(scope, OrderedDict())
            entries[q] = CacheEntry(q, vec, answer, citations, self._clock(), meta=meta)
            entries.move_to_end(q)
            while len(entries) > self.max_entries:
                entries.popitem(last=False)  # evict least recently used

    def clear(self) -> None:
        with self._lock:
            self._scopes.clear()
