"""SQLAlchemy 2.0 async models and dual PostgreSQL pgvector / SQLite schema management."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for QazaqRAG-Prod tables."""


class CorpusChunkORM(Base):
    """SQLite/portable ORM representation of corpus_chunks (Postgres uses native pgvector DDL)."""

    __tablename__ = "corpus_chunks"
    __table_args__ = (
        Index("idx_corpus_chunks_lang_source", "language", "source_type"),
    )

    chunk_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    doc_id: Mapped[str] = mapped_column(String(128), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str] = mapped_column(String(8), nullable=False)
    article_ref: Mapped[str] = mapped_column(String(128), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    effective_date: Mapped[str] = mapped_column(String(32), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )


class QueryTraceORM(Base):
    """Privacy-preserving query trace log (stores query SHA-256 hash by default)."""

    __tablename__ = "query_traces"
    __table_args__ = (
        Index("idx_query_traces_created_at", "created_at"),
    )

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    channel: Mapped[str] = mapped_column(String(16), nullable=False)
    language: Mapped[str] = mapped_column(String(8), nullable=False)
    query_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy: Mapped[str] = mapped_column(String(32), nullable=False, default="hybrid_rerank")
    top_chunk_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    rerank_top_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    tokens_in: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )


def format_pgvector(values: Sequence[float]) -> str:
    """Serialize float sequence to pgvector text literal '[v1,v2,...]'."""
    return "[" + ",".join(f"{float(v):.6f}" for v in values) + "]"


def parse_embedding(raw: str | Sequence[float]) -> list[float]:
    """Parse embedding from JSON text, pgvector literal, or float sequence."""
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return [float(x) for x in parsed]
    return [float(x) for x in raw]


def create_async_db_engine(database_url: str) -> AsyncEngine:
    """Create a configured async SQLAlchemy engine, ensuring SQLite parent directories exist."""
    if database_url.startswith("sqlite+aiosqlite:///") and ":memory:" not in database_url:
        raw_path = database_url.removeprefix("sqlite+aiosqlite:///")
        if raw_path:
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    return create_async_engine(database_url, echo=False, future=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to an engine."""
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def ensure_schema(engine: AsyncEngine, embedding_dim: int = 256) -> bool:
    """Create schema and indexes; returns True if PostgreSQL pgvector HNSW index is active."""
    if engine.dialect.name == "postgresql":
        ddl_statements = [
            "CREATE EXTENSION IF NOT EXISTS vector",
            f"""
            CREATE TABLE IF NOT EXISTS corpus_chunks (
                chunk_id       VARCHAR(128) PRIMARY KEY,
                doc_id         VARCHAR(128) NOT NULL,
                source_type    VARCHAR(64)  NOT NULL,
                language       VARCHAR(8)   NOT NULL CHECK (language IN ('kz', 'ru', 'en')),
                article_ref    VARCHAR(128) NOT NULL,
                title          TEXT         NOT NULL,
                content        TEXT         NOT NULL,
                effective_date VARCHAR(32)  NOT NULL,
                sha256         VARCHAR(64)  NOT NULL,
                tsv            TSVECTOR GENERATED ALWAYS AS (
                    setweight(to_tsvector('simple', coalesce(article_ref, '')), 'A') ||
                    setweight(to_tsvector('simple', coalesce(title, '')), 'B') ||
                    setweight(to_tsvector('simple', coalesce(content, '')), 'C')
                ) STORED,
                embedding      VECTOR({int(embedding_dim)}) NOT NULL,
                created_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_corpus_chunks_embedding_hnsw
                ON corpus_chunks
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_corpus_chunks_tsv_gin
                ON corpus_chunks
                USING gin (tsv)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_corpus_chunks_lang_source
                ON corpus_chunks (language, source_type)
            """,
            """
            CREATE TABLE IF NOT EXISTS query_traces (
                trace_id            VARCHAR(64)  PRIMARY KEY,
                channel             VARCHAR(16)  NOT NULL CHECK (
                    channel IN ('api', 'telegram', 'web')
                ),
                language            VARCHAR(8)   NOT NULL,
                query_hash          VARCHAR(64)  NOT NULL,
                strategy            VARCHAR(32)  NOT NULL DEFAULT 'hybrid_rerank',
                top_chunk_ids_json  TEXT         NOT NULL DEFAULT '[]',
                rerank_top_score    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                abstained           BOOLEAN      NOT NULL DEFAULT FALSE,
                latency_ms          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                tokens_in           INTEGER      NOT NULL DEFAULT 0,
                tokens_out          INTEGER      NOT NULL DEFAULT 0,
                estimated_cost_usd  DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_query_traces_created_at
                ON query_traces (created_at DESC)
            """,
        ]
        async with engine.begin() as conn:
            for stmt in ddl_statements:
                await conn.execute(text(stmt))
        return True

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return False


async def check_hnsw_index_active(engine: AsyncEngine) -> bool:
    """Return True if PostgreSQL HNSW index on corpus_chunks exists."""
    if engine.dialect.name != "postgresql":
        return False
    query = text(
        """
        SELECT 1
        FROM pg_indexes
        WHERE tablename = 'corpus_chunks'
          AND indexname = 'idx_corpus_chunks_embedding_hnsw'
        LIMIT 1
        """
    )
    async with engine.connect() as conn:
        result = await conn.execute(query)
        return result.scalar() is not None
