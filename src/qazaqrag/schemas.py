"""Strict Pydantic v2 data contracts for QazaqRAG-Prod."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Language = Literal["kz", "ru", "en"]
SourceType = Literal["labor_code", "egov_service", "astana_hub"]
RetrievalStrategy = Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]
ChannelType = Literal["api", "telegram", "web"]


class CorpusChunkRecord(BaseModel):
    """A single structured corpus chunk from the frozen trilingual legal/public-service dataset."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=3, max_length=128)
    doc_id: str = Field(min_length=2, max_length=128)
    source_type: SourceType
    language: Language
    article_ref: str = Field(min_length=2, max_length=128)
    title: str = Field(min_length=2)
    text: str = Field(min_length=20)
    effective_date: str = Field(min_length=4, max_length=32)
    sha256: str = Field(min_length=64, max_length=64)


class RetrievedChunk(BaseModel):
    """Chunk returned by a retrieval or reranking stage with stage scores."""

    chunk_id: str
    doc_id: str
    source_type: SourceType
    language: Language
    article_ref: str
    title: str
    text: str
    score: float
    dense_score: float | None = None
    lexical_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rank: int = Field(ge=1)


class Citation(BaseModel):
    """Grounded citation verified against retrieved context."""

    chunk_id: str
    article_ref: str
    quote: str
    title: str = ""
    verified: bool = True


class SpanTiming(BaseModel):
    """Per-stage latency and metadata span for trace waterfall visualization."""

    name: str
    latency_ms: float = Field(ge=0.0)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    query: str = Field(min_length=2, max_length=1000)
    language: Language | None = None
    source_type: SourceType | None = None
    strategy: RetrievalStrategy = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=15)
    channel: ChannelType = "api"


class AskResponse(BaseModel):
    """Full grounded response from POST /ask."""

    trace_id: str
    query: str
    detected_language: Language
    strategy: RetrievalStrategy
    answer: str
    citations: list[Citation]
    abstained: bool
    abstention_reason: str | None = None
    rerank_top_score: float
    abstention_tau: float
    retrieved_chunks: list[RetrievedChunk]
    spans: list[SpanTiming]
    total_latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    estimated_cost_usd: float = 0.0
    disclaimer: str


class RetrieveRequest(BaseModel):
    """Request payload for POST /retrieve."""

    query: str = Field(min_length=2, max_length=1000)
    language: Language | None = None
    source_type: SourceType | None = None
    strategy: RetrievalStrategy = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=30)


class RetrieveResponse(BaseModel):
    """Raw retrieval debug response from POST /retrieve."""

    query: str
    detected_language: Language
    strategy: RetrievalStrategy
    chunks: list[RetrievedChunk]
    spans: list[SpanTiming]
    total_latency_ms: float


class TraceSummary(BaseModel):
    """Privacy-preserving trace summary returned by GET /traces/recent."""

    trace_id: str
    channel: ChannelType
    language: str
    query_hash: str
    strategy: str
    top_chunk_ids: list[str]
    rerank_top_score: float
    abstained: bool
    latency_ms: float
    tokens_in: int
    tokens_out: int
    estimated_cost_usd: float
    created_at: datetime


class HealthResponse(BaseModel):
    """Service health metadata returned by GET /health."""

    status: Literal["ok", "degraded"]
    db_backend: Literal["postgresql_pgvector", "sqlite_fallback"]
    hnsw_index_active: bool
    indexed_chunks: int
    embedding_provider: str
    reranker_provider: str
    llm_provider: str
    langfuse_mode: Literal["cloud", "jsonl_fallback"]
    abstention_tau: float


class MetricInterval(BaseModel):
    """Point estimate with 95% confidence interval."""

    mean: float
    ci_low: float
    ci_high: float


class StrategyEvalSummary(BaseModel):
    """Aggregated evaluation metrics for a single retrieval strategy."""

    strategy: str
    recall_at_5: MetricInterval
    mrr_at_5: MetricInterval
    ndcg_at_5: MetricInterval
    abstention_f1: float
    abstention_precision: float
    abstention_recall: float
    citation_precision: float
    avg_latency_ms: float


class EvalReport(BaseModel):
    """Full 4-way retrieval ablation report."""

    corpus_chunks: int
    calibration_n: int
    holdout_n: int
    tuned_tau: float
    strategies: list[StrategyEvalSummary]
    per_language_hybrid_rerank: dict[str, dict[str, float]]
