"""Idempotent batch ingestion of the frozen JSONL corpus into PostgreSQL pgvector or SQLite."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine

from qazaqrag.config import Settings, get_settings
from qazaqrag.db.models import (
    CorpusChunkORM,
    create_async_db_engine,
    create_session_factory,
    ensure_schema,
    format_pgvector,
)
from qazaqrag.schemas import CorpusChunkRecord


class BatchEmbedder(Protocol):
    """Minimal embedding provider protocol used by ingestion."""

    dim: int

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


def load_corpus_jsonl(corpus_path: Path) -> list[CorpusChunkRecord]:
    """Load and validate frozen corpus chunks from JSONL."""
    records: list[CorpusChunkRecord] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(CorpusChunkRecord.model_validate_json(stripped))
    return records


async def ingest_corpus(
    engine: AsyncEngine,
    corpus_path: Path,
    embedder: BatchEmbedder,
    batch_size: int = 128,
) -> dict[str, int]:
    """Idempotently upsert corpus chunks with embeddings. Skips unchanged SHA-256 rows."""
    await ensure_schema(engine, embedding_dim=embedder.dim)
    records = load_corpus_jsonl(corpus_path)

    existing_hashes: dict[str, str] = {}
    async with engine.connect() as conn:
        rows = await conn.execute(text("SELECT chunk_id, sha256 FROM corpus_chunks"))
        for chunk_id, sha256 in rows.fetchall():
            existing_hashes[str(chunk_id)] = str(sha256)

    to_upsert = [rec for rec in records if existing_hashes.get(rec.chunk_id) != rec.sha256]
    if not to_upsert:
        return {"total": len(records), "upserted": 0, "skipped": len(records)}

    is_pg = engine.dialect.name == "postgresql"
    upserted = 0

    for start in range(0, len(to_upsert), batch_size):
        batch = to_upsert[start : start + batch_size]
        texts_to_embed = [f"{r.article_ref} {r.title}\n{r.text}" for r in batch]
        vectors = await embedder.embed_texts(texts_to_embed)

        if is_pg:
            upsert_sql = text(
                """
                INSERT INTO corpus_chunks (
                    chunk_id, doc_id, source_type, language, article_ref,
                    title, content, effective_date, sha256, embedding
                ) VALUES (
                    :chunk_id, :doc_id, :source_type, :language, :article_ref,
                    :title, :content, :effective_date, :sha256, CAST(:embedding AS vector)
                )
                ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id,
                    source_type = EXCLUDED.source_type,
                    language = EXCLUDED.language,
                    article_ref = EXCLUDED.article_ref,
                    title = EXCLUDED.title,
                    content = EXCLUDED.content,
                    effective_date = EXCLUDED.effective_date,
                    sha256 = EXCLUDED.sha256,
                    embedding = EXCLUDED.embedding
                """
            )
            params = [
                {
                    "chunk_id": rec.chunk_id,
                    "doc_id": rec.doc_id,
                    "source_type": rec.source_type,
                    "language": rec.language,
                    "article_ref": rec.article_ref,
                    "title": rec.title,
                    "content": rec.text,
                    "effective_date": rec.effective_date,
                    "sha256": rec.sha256,
                    "embedding": format_pgvector(vec),
                }
                for rec, vec in zip(batch, vectors, strict=True)
            ]
            async with engine.begin() as conn:
                await conn.execute(upsert_sql, params)
        else:
            session_factory = create_session_factory(engine)
            async with session_factory() as session:
                for rec, vec in zip(batch, vectors, strict=True):
                    await session.merge(
                        CorpusChunkORM(
                            chunk_id=rec.chunk_id,
                            doc_id=rec.doc_id,
                            source_type=rec.source_type,
                            language=rec.language,
                            article_ref=rec.article_ref,
                            title=rec.title,
                            content=rec.text,
                            effective_date=rec.effective_date,
                            sha256=rec.sha256,
                            embedding=json.dumps([round(float(x), 6) for x in vec]),
                        )
                    )
                await session.commit()
        upserted += len(batch)

    return {
        "total": len(records),
        "upserted": upserted,
        "skipped": len(records) - upserted,
    }


async def count_indexed_chunks(engine: AsyncEngine) -> int:
    """Return total rows currently stored in corpus_chunks."""
    if engine.dialect.name == "postgresql":
        async with engine.connect() as conn:
            res = await conn.execute(text("SELECT COUNT(*) FROM corpus_chunks"))
            return int(res.scalar_one())
    session_factory = create_session_factory(engine)
    async with session_factory() as session:
        res = await session.execute(select(func.count()).select_from(CorpusChunkORM))
        return int(res.scalar_one())


async def _run_cli(settings: Settings) -> dict[str, int]:
    from qazaqrag.retrieval.embeddings import build_embedder

    engine = create_async_db_engine(settings.database_url)
    try:
        embedder = build_embedder(settings)
        return await ingest_corpus(engine, settings.corpus_path, embedder)
    finally:
        await engine.dispose()


def main() -> None:
    """CLI entrypoint for `qazaqrag-ingest`."""
    settings = get_settings()
    stats = asyncio.run(_run_cli(settings))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
