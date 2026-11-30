"""Wire real dependencies from Settings. The API and CLI both build the app through here."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from biosentinel.cache.semantic import SemanticCache
from biosentinel.config import Settings
from biosentinel.db import Database
from biosentinel.llm.client import AgentausClient
from biosentinel.llm.resilient import CircuitBreaker, Provider, ResilientLLM, RetryPolicy
from biosentinel.llm.types import LLMClient
from biosentinel.observability.tracing import Tracer
from biosentinel.pipeline import Pipeline
from biosentinel.prompts.registry import load_prompt
from biosentinel.rag.embeddings import HashingEmbedder
from biosentinel.rag.retriever import Retriever
from biosentinel.rag.store import InMemoryVectorStore
from biosentinel.tools.builtin import default_registry

log = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    db: Database
    pipeline: Pipeline
    tracer: Tracer


def build_llm(settings: Settings) -> LLMClient:
    """Primary = large model, fallback = small model, both onshore Agentaus.

    One HTTP client per model keeps connection pools independent. Add another onshore provider
    here (e.g. a self-hosted model) and it automatically inherits the whole pipeline.
    """

    def client(model: str) -> AgentausClient:
        return AgentausClient(
            settings.agentaus_api_key.get_secret_value(),
            settings.agentaus_base_url,
            model,
            connect_timeout_s=settings.connect_timeout_s,
            read_timeout_s=settings.read_timeout_s,
            user_agent=settings.user_agent,
        )

    def breaker() -> CircuitBreaker:
        return CircuitBreaker(settings.breaker_failure_threshold, settings.breaker_recovery_s)

    providers = [
        Provider("agentaus-large", client(settings.model_large), settings.model_large, breaker())
    ]
    if settings.model_small != settings.model_large:
        providers.append(
            Provider(
                "agentaus-small", client(settings.model_small), settings.model_small, breaker()
            )
        )
    return ResilientLLM(providers, RetryPolicy(max_retries=settings.max_retries))


def build_retriever(settings: Settings) -> Retriever:
    embedder = HashingEmbedder()
    path = Path(settings.index_path)
    if (path / "chunks.json").exists():
        store = InMemoryVectorStore.load(path)
        if store.embedder_name != embedder.name:
            raise RuntimeError(
                f"index built with {store.embedder_name}, runtime uses "
                f"{embedder.name}; re-run biosentinel-ingest"
            )
    else:
        log.warning("no index at %s — answers will say 'I don't know' until you ingest", path)
        store = InMemoryVectorStore(embedder.name)
    return Retriever(embedder, store, settings.retrieval_k, settings.retrieval_min_score)


def build_container(
    settings: Settings, *, llm: LLMClient | None = None, retriever: Retriever | None = None
) -> Container:
    db = Database(settings.database_url)
    db.create_all()  # TODO(prod): replace with Alembic migrations
    retriever = retriever or build_retriever(settings)
    tracer = Tracer()
    pipeline = Pipeline(
        settings=settings,
        db=db,
        llm=llm or build_llm(settings),
        retriever=retriever,
        tools=default_registry(),
        prompt=load_prompt(settings.prompt_version),
        tracer=tracer,
        cache=SemanticCache(retriever.embedder, settings.cache_similarity, settings.cache_ttl_s),
    )
    return Container(settings, db, pipeline, tracer)
