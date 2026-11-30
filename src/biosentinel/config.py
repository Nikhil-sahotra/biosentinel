"""Runtime configuration, loaded from environment variables / `.env`.

Secrets are `SecretStr` so they never show up in reprs, logs or tracebacks.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INSECURE_SECRETS = {"", "change-me", "secret", "dev"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="BIOSENTINEL_", extra="ignore", populate_by_name=True
    )

    env: Literal["dev", "test", "prod"] = "dev"

    # --- LLM provider (Agentaus) ---
    agentaus_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("AGENTAUS_API_KEY")
    )
    agentaus_base_url: str = Field(
        default="https://agentaus.com.au/api/v1",
        validation_alias=AliasChoices("AGENTAUS_BASE_URL"),
    )
    model_large: str = "agentaus.v1"
    model_small: str = "agentaus.v1"
    # Agentaus sits behind a WAF that rejects default library user agents.
    user_agent: str = "biosentinel/0.1"

    # --- Reliability (Layer 11) ---
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 60.0
    max_retries: int = 2
    breaker_failure_threshold: int = 5
    breaker_recovery_s: float = 60.0

    # --- Agent ---
    max_agent_steps: int = 5
    history_turns: int = 10
    context_char_budget: int = 24_000
    prompt_version: str = "v1"

    # --- RAG (Layer 3) ---
    index_path: str = "data/index"
    retrieval_k: int = 5
    retrieval_min_score: float = 0.15

    # --- Cache (Layer 10) ---
    cache_enabled: bool = True
    cache_similarity: float = 0.95
    cache_ttl_s: int = 24 * 3600

    # --- Storage / auth (Layers 5, 7) ---
    database_url: str = "sqlite:///./biosentinel.db"
    jwt_secret: SecretStr = SecretStr("change-me")
    jwt_ttl_s: int = 8 * 3600
    jwt_issuer: str = "biosentinel"

    # --- Approvals (Layer 8) ---
    approval_ttl_s: int = 24 * 3600

    # --- API hardening ---
    max_message_chars: int = 4_000
    rate_limit_per_minute: int = 30

    @model_validator(mode="after")
    def _prod_requires_real_secrets(self) -> Settings:
        if self.env == "prod":
            if (
                self.jwt_secret.get_secret_value() in _INSECURE_SECRETS
                or len(self.jwt_secret.get_secret_value()) < 32
            ):
                raise ValueError(
                    "BIOSENTINEL_JWT_SECRET must be a strong secret (>=32 chars) in prod"
                )
            if not self.agentaus_api_key.get_secret_value():
                raise ValueError("AGENTAUS_API_KEY is required in prod")
            if self.database_url.startswith("sqlite"):
                raise ValueError("Use Postgres (BIOSENTINEL_DATABASE_URL) in prod, not SQLite")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
