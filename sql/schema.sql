-- QazaqRAG-Prod: PostgreSQL 16 + pgvector HNSW + GIN Hybrid Store Schema
-- Embedding dimension defaults to 256 for CI/offline mock vectors;
-- switch to VECTOR(1024) when indexing offline BAAI/bge-m3 embeddings.

CREATE EXTENSION IF NOT EXISTS vector;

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
    embedding      VECTOR(256)  NOT NULL,
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- HNSW cosine similarity index for sub-millisecond ANN dense retrieval
CREATE INDEX IF NOT EXISTS idx_corpus_chunks_embedding_hnsw
    ON corpus_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN full-text search index for trilingual lexical retrieval
CREATE INDEX IF NOT EXISTS idx_corpus_chunks_tsv_gin
    ON corpus_chunks
    USING gin (tsv);

-- Composite B-tree index for language and source-domain filtering
CREATE INDEX IF NOT EXISTS idx_corpus_chunks_lang_source
    ON corpus_chunks (language, source_type);

-- Privacy-preserving query telemetry (stores SHA-256 query hash by default)
CREATE TABLE IF NOT EXISTS query_traces (
    trace_id            VARCHAR(64)  PRIMARY KEY,
    channel             VARCHAR(16)  NOT NULL CHECK (channel IN ('api', 'telegram', 'web')),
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
);

CREATE INDEX IF NOT EXISTS idx_query_traces_created_at
    ON query_traces (created_at DESC);
