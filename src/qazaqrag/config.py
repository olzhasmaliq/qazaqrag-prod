"""Application configuration loaded from environment variables via Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for QazaqRAG-Prod."""

    model_config = SettingsConfigDict(
        env_prefix="QAZAQRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="sqlite+aiosqlite:///./.eval_cache/qazaqrag_dev.db",
        description="SQLAlchemy async URL (postgresql+asyncpg:// or sqlite+aiosqlite://).",
    )
    corpus_path: Path = Field(
        default=Path("data/corpus/kz_public_docs.jsonl"),
        description="Path to frozen trilingual JSONL corpus.",
    )
    embedding_dim: int = Field(default=256, ge=32, le=4096)

    # Providers
    embedding_provider: Literal["mock", "openai", "bge_m3"] = "mock"
    embedding_model: str = "BAAI/bge-m3"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None

    reranker_provider: Literal["mock", "cohere", "jina", "bge_reranker"] = "mock"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_base_url: str | None = None
    reranker_api_key: str | None = None

    llm_provider: Literal["mock", "openai"] = "mock"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_api_key: str | None = None

    # Retrieval & abstention
    rrf_k: int = Field(default=60, ge=1, le=500)
    rrf_alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    abstention_tau: float = Field(default=0.365, ge=0.0, le=1.0)
    dense_top_k: int = Field(default=30, ge=5, le=200)
    lexical_top_k: int = Field(default=30, ge=5, le=200)
    rrf_top_k: int = Field(default=15, ge=5, le=100)
    final_top_k: int = Field(default=5, ge=1, le=20)

    # API Security & rate limiting
    dev_mode: bool = True
    api_key: str | None = None
    rate_limit_per_min: int = Field(default=30, ge=1, le=10000)

    # Observability (Langfuse env vars also read explicitly without prefix)
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str | None = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias="LANGFUSE_HOST",
    )
    trace_log_path: Path = Field(default=Path("logs/traces.jsonl"))

    # Telegram Bot
    telegram_bot_token: str | None = Field(default=None, validation_alias="TELEGRAM_BOT_TOKEN")
    telegram_webhook_url: str | None = Field(
        default=None,
        validation_alias="TELEGRAM_WEBHOOK_URL",
    )
    telegram_webhook_secret: str | None = Field(
        default=None,
        validation_alias="TELEGRAM_WEBHOOK_SECRET",
    )
    api_base_url: str = "http://127.0.0.1:8000"
    bot_rate_limit_per_min: int = Field(default=10, ge=1, le=600)

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
