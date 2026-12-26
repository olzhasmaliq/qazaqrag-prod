"""FastAPI edge service for QazaqRAG-Prod with auth, rate limiting, and Prometheus metrics."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse, PlainTextResponse

from qazaqrag.api.ratelimit import SlidingWindowRateLimiter
from qazaqrag.config import Settings, get_settings
from qazaqrag.db.ingest import count_indexed_chunks, ingest_corpus
from qazaqrag.db.models import check_hnsw_index_active, create_async_db_engine, ensure_schema
from qazaqrag.pipeline import QazaqRAGPipeline
from qazaqrag.retrieval.embeddings import build_embedder
from qazaqrag.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    RetrieveRequest,
    RetrieveResponse,
    TraceSummary,
)

CONSOLE_HTML_PATH = Path(__file__).with_name("console.html")
LATENCY_BUCKETS_MS: tuple[float, ...] = (5.0, 15.0, 50.0, 150.0, 500.0, 1500.0, 5000.0)


@dataclass
class MetricsStore:
    """Lightweight in-process Prometheus metrics accumulator."""

    requests_total: int = 0
    abstentions_total: int = 0
    tokens_in_total: int = 0
    tokens_out_total: int = 0
    cost_usd_total: float = 0.0
    latency_ms_sum: float = 0.0
    latency_ms_count: int = 0
    latency_buckets: dict[float, int] = field(
        default_factory=lambda: dict.fromkeys(LATENCY_BUCKETS_MS, 0)
    )

    def observe(self, resp: AskResponse) -> None:
        self.requests_total += 1
        if resp.abstained:
            self.abstentions_total += 1
        self.tokens_in_total += resp.tokens_in
        self.tokens_out_total += resp.tokens_out
        self.cost_usd_total += resp.estimated_cost_usd
        self.latency_ms_sum += resp.total_latency_ms
        self.latency_ms_count += 1
        for bound in LATENCY_BUCKETS_MS:
            if resp.total_latency_ms <= bound:
                self.latency_buckets[bound] += 1

    def render_prometheus(self) -> str:
        rate = (
            self.abstentions_total / self.requests_total
            if self.requests_total > 0
            else 0.0
        )
        lines = [
            "# HELP qazaqrag_requests_total Total /ask requests processed.",
            "# TYPE qazaqrag_requests_total counter",
            f"qazaqrag_requests_total {self.requests_total}",
            "# HELP qazaqrag_abstentions_total Total abstained /ask responses.",
            "# TYPE qazaqrag_abstentions_total counter",
            f"qazaqrag_abstentions_total {self.abstentions_total}",
            "# HELP qazaqrag_abstention_rate Current cumulative abstention ratio.",
            "# TYPE qazaqrag_abstention_rate gauge",
            f"qazaqrag_abstention_rate {rate:.6f}",
            "# HELP qazaqrag_tokens_in_total Cumulative prompt tokens sent to LLM.",
            "# TYPE qazaqrag_tokens_in_total counter",
            f"qazaqrag_tokens_in_total {self.tokens_in_total}",
            "# HELP qazaqrag_tokens_out_total Cumulative completion tokens received from LLM.",
            "# TYPE qazaqrag_tokens_out_total counter",
            f"qazaqrag_tokens_out_total {self.tokens_out_total}",
            "# HELP qazaqrag_estimated_cost_usd_total Cumulative estimated LLM USD spend.",
            "# TYPE qazaqrag_estimated_cost_usd_total counter",
            f"qazaqrag_estimated_cost_usd_total {self.cost_usd_total:.8f}",
            "# HELP qazaqrag_request_latency_ms End-to-end /ask latency histogram in ms.",
            "# TYPE qazaqrag_request_latency_ms histogram",
        ]
        for bound in LATENCY_BUCKETS_MS:
            lines.append(
                f'qazaqrag_request_latency_ms_bucket{{le="{bound:.0f}"}} '
                f"{self.latency_buckets[bound]}"
            )
        lines.append(
            f'qazaqrag_request_latency_ms_bucket{{le="+Inf"}} {self.latency_ms_count}'
        )
        lines.append(f"qazaqrag_request_latency_ms_sum {self.latency_ms_sum:.3f}")
        lines.append(f"qazaqrag_request_latency_ms_count {self.latency_ms_count}")
        return "\n".join(lines) + "\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create configured FastAPI application with lifespan-managed DB and pipeline."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = create_async_db_engine(cfg.database_url)
        embedder = build_embedder(cfg)
        await ensure_schema(engine, embedding_dim=embedder.dim)
        if cfg.corpus_path.exists():
            current_count = await count_indexed_chunks(engine)
            if current_count == 0:
                await ingest_corpus(engine, cfg.corpus_path, embedder)
        pipeline = QazaqRAGPipeline(engine=engine, settings=cfg, embedder=embedder)

        application.state.settings = cfg
        application.state.engine = engine
        application.state.pipeline = pipeline
        application.state.metrics = MetricsStore()
        application.state.limiter = SlidingWindowRateLimiter(
            max_requests=cfg.rate_limit_per_min,
            window_seconds=60.0,
        )
        try:
            yield
        finally:
            await engine.dispose()

    application = FastAPI(
        title="QazaqRAG-Prod",
        version="0.1.0",
        description=(
            "Production-oriented trilingual (KZ / RU / EN) enterprise Hybrid RAG service "
            "over Kazakhstan Labor Code, eGov.kz, and Astana Hub guides."
        ),
        lifespan=lifespan,
    )

    def _verify_auth(
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> None:
        runtime_cfg: Settings = request.app.state.settings
        if runtime_cfg.dev_mode or not runtime_cfg.api_key:
            return
        presented: str | None = None
        if authorization and authorization.lower().startswith("bearer "):
            presented = authorization[7:].strip()
        elif x_api_key:
            presented = x_api_key.strip()
        if not presented or not secrets.compare_digest(presented, runtime_cfg.api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer / X-API-Key credential.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def _enforce_rate_limit(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.limiter
        client_host = request.client.host if request.client else "anonymous"
        decision = limiter.check(client_host)
        if not decision.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry after cooldown.",
                headers={"Retry-After": str(max(1, int(decision.retry_after_seconds)))},
            )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def console_ui() -> HTMLResponse:
        html = CONSOLE_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        runtime_cfg: Settings = request.app.state.settings
        engine = request.app.state.engine
        chunks_count = await count_indexed_chunks(engine)
        hnsw_active = await check_hnsw_index_active(engine)
        backend = (
            "postgresql_pgvector"
            if engine.dialect.name == "postgresql"
            else "sqlite_fallback"
        )
        langfuse_mode = "cloud" if runtime_cfg.langfuse_enabled else "jsonl_fallback"
        return HealthResponse(
            status="ok" if chunks_count > 0 else "degraded",
            db_backend=backend,  # type: ignore[arg-type]
            hnsw_index_active=hnsw_active,
            indexed_chunks=chunks_count,
            embedding_provider=runtime_cfg.embedding_provider,
            reranker_provider=runtime_cfg.reranker_provider,
            llm_provider=runtime_cfg.llm_provider,
            langfuse_mode=langfuse_mode,  # type: ignore[arg-type]
            abstention_tau=runtime_cfg.abstention_tau,
        )

    @application.post(
        "/ask",
        response_model=AskResponse,
        dependencies=[Depends(_verify_auth), Depends(_enforce_rate_limit)],
    )
    async def ask_endpoint(payload: AskRequest, request: Request) -> AskResponse:
        pipeline: QazaqRAGPipeline = request.app.state.pipeline
        metrics: MetricsStore = request.app.state.metrics
        resp = await pipeline.ask(payload, persist_trace=True)
        metrics.observe(resp)
        return resp

    @application.post(
        "/retrieve",
        response_model=RetrieveResponse,
        dependencies=[Depends(_verify_auth), Depends(_enforce_rate_limit)],
    )
    async def retrieve_endpoint(payload: RetrieveRequest, request: Request) -> RetrieveResponse:
        pipeline: QazaqRAGPipeline = request.app.state.pipeline
        return await pipeline.retrieve_only(payload)

    @application.get("/traces/recent", response_model=list[TraceSummary])
    async def traces_recent(request: Request, limit: int = 30) -> list[TraceSummary]:
        clamped = max(1, min(limit, 100))
        pipeline: QazaqRAGPipeline = request.app.state.pipeline
        return await pipeline.recent_traces(limit=clamped)

    @application.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics(request: Request) -> PlainTextResponse:
        metrics: MetricsStore = request.app.state.metrics
        return PlainTextResponse(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return application


app = create_app()
