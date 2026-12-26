"""Real PostgreSQL 16 + pgvector HNSW + GIN integration test (runs in CI Job 2)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import text

from qazaqrag.config import Settings
from qazaqrag.db.ingest import count_indexed_chunks, ingest_corpus
from qazaqrag.db.models import check_hnsw_index_active, create_async_db_engine
from qazaqrag.pipeline import QazaqRAGPipeline
from qazaqrag.retrieval.embeddings import MockHashEmbedder
from qazaqrag.schemas import AskRequest, RetrieveRequest

PG_URL = os.environ.get("QAZAQRAG_TEST_POSTGRES_URL")
CORPUS_PATH = Path("data/corpus/kz_public_docs.jsonl")


@pytest.mark.skipif(
    not PG_URL,
    reason="Set QAZAQRAG_TEST_POSTGRES_URL to run real PostgreSQL 16 pgvector HNSW E2E test",
)
async def test_pgvector_hnsw_and_gin_end_to_end(tmp_path: Path) -> None:
    assert PG_URL is not None
    settings = Settings(
        database_url=PG_URL,
        corpus_path=CORPUS_PATH,
        embedding_dim=256,
        embedding_provider="mock",
        reranker_provider="mock",
        llm_provider="mock",
        abstention_tau=0.42,
        trace_log_path=tmp_path / "pg_traces.jsonl",
    )
    engine = create_async_db_engine(PG_URL)
    embedder = MockHashEmbedder(dim=256)
    try:
        stats = await ingest_corpus(engine, CORPUS_PATH, embedder)
        assert stats["total"] >= 1000
        assert await count_indexed_chunks(engine) == stats["total"]
        assert await check_hnsw_index_active(engine) is True

        # Confirm GIN tsvector index is also present in pg_indexes
        async with engine.connect() as conn:
            idx_rows = (
                await conn.execute(
                    text(
                        """
                        SELECT indexname
                        FROM pg_indexes
                        WHERE tablename = 'corpus_chunks'
                        """
                    )
                )
            ).fetchall()
        idx_names = {str(r[0]) for r in idx_rows}
        assert "idx_corpus_chunks_embedding_hnsw" in idx_names
        assert "idx_corpus_chunks_tsv_gin" in idx_names

        pipeline = QazaqRAGPipeline(engine=engine, settings=settings, embedder=embedder)

        # Dense HNSW query
        dense_res = await pipeline.retrieve_only(
            RetrieveRequest(
                query="Minimum paid annual labor leave under Article 88",
                strategy="dense",
                top_k=5,
            )
        )
        assert len(dense_res.chunks) == 5
        assert any(s.metadata.get("backend") == "pgvector_hnsw" for s in dense_res.spans)

        # Lexical GIN tsvector query
        lex_res = await pipeline.retrieve_only(
            RetrieveRequest(
                query="ЭЦП онлайн биометрия НУЦ",
                strategy="bm25",
                top_k=5,
            )
        )
        assert len(lex_res.chunks) >= 1
        assert any(s.metadata.get("backend") == "postgres_gin" for s in lex_res.spans)

        # Full hybrid RRF + rerank + abstention + citation verification + DB trace
        ask_res = await pipeline.ask(
            AskRequest(
                query="ҚР Еңбек кодексі бойынша үстеме жұмыстың айлық шегі қанша сағат?",
                strategy="hybrid_rerank",
                top_k=5,
                channel="api",
            ),
            persist_trace=True,
        )
        assert ask_res.detected_language == "kz"
        assert ask_res.abstained is False
        assert len(ask_res.citations) >= 1
        assert all(c.verified for c in ask_res.citations)

        recent = await pipeline.recent_traces(limit=5)
        assert any(tr.trace_id == ask_res.trace_id for tr in recent)
    finally:
        await engine.dispose()
