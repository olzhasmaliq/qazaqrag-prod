"""End-to-end 4-stage RAG pipeline orchestrator with abstention gate, verifier, and tracing."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncEngine

from qazaqrag.config import Settings
from qazaqrag.db.models import QueryTraceORM, create_session_factory
from qazaqrag.generation.llm import GroundedLLM, build_llm
from qazaqrag.generation.verifier import verify_citations
from qazaqrag.observability.tracing import RAGTracer, hash_query
from qazaqrag.retrieval.embeddings import Embedder, build_embedder
from qazaqrag.retrieval.retriever import (
    HybridRetriever,
    Reranker,
    build_reranker,
    localized_refusal,
)
from qazaqrag.schemas import (
    AskRequest,
    AskResponse,
    RetrieveRequest,
    RetrieveResponse,
    SpanTiming,
    TraceSummary,
)

DEMO_DISCLAIMER = (
    "Engineering demonstration over a frozen public-guide/synthetic benchmark corpus. "
    "Not legal or HR advice."
)


class QazaqRAGPipeline:
    """Stateless async RAG pipeline wired to PostgreSQL/SQLite, embedder, reranker, LLM & tracer."""

    def __init__(
        self,
        engine: AsyncEngine,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: GroundedLLM | None = None,
        tracer: RAGTracer | None = None,
    ) -> None:
        self.engine = engine
        self.settings = settings
        self.embedder = embedder or build_embedder(settings)
        self.reranker = reranker or build_reranker(settings)
        self.llm = llm or build_llm(settings)
        self.tracer = tracer or RAGTracer(settings)
        self.retriever = HybridRetriever(
            engine=engine,
            embedder=self.embedder,
            reranker=self.reranker,
            settings=settings,
        )
        self._session_factory = create_session_factory(engine)

    async def retrieve_only(self, request: RetrieveRequest) -> RetrieveResponse:
        """Execute raw retrieval for debugging or ablation."""
        t_start = time.perf_counter()
        chunks, detected_lang, spans = await self.retriever.retrieve(
            query=request.query,
            strategy=request.strategy,
            language=request.language,
            source_type=request.source_type,
            top_k=request.top_k,
        )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        return RetrieveResponse(
            query=request.query,
            detected_language=detected_lang,
            strategy=request.strategy,
            chunks=chunks,
            spans=spans,
            total_latency_ms=total_ms,
        )

    async def ask(self, request: AskRequest, persist_trace: bool = True) -> AskResponse:
        """Run retrieval, abstention gate, grounded LLM, citation verifier, and tracing."""
        t_start = time.perf_counter()
        trace_id = self.tracer.new_trace_id()

        chunks, detected_lang, spans = await self.retriever.retrieve(
            query=request.query,
            strategy=request.strategy,
            language=request.language,
            source_type=request.source_type,
            top_k=request.top_k,
        )

        # Stage 4b: Calibrated Abstention Gate (zero LLM tokens wasted on out-of-scope queries)
        t_gate = time.perf_counter()
        should_abstain, abstention_reason, top_score = self.retriever.check_abstention(
            chunks=chunks,
            detected_language=detected_lang,
            tau=self.settings.abstention_tau,
        )
        spans.append(
            SpanTiming(
                name="abstention_gate",
                latency_ms=round((time.perf_counter() - t_gate) * 1000.0, 3),
                metadata={
                    "abstained": should_abstain,
                    "top_score": round(top_score, 4),
                    "tau": self.settings.abstention_tau,
                    "reason": abstention_reason or "passed",
                },
            )
        )

        tokens_in = 0
        tokens_out = 0
        cost_usd = 0.0

        if should_abstain:
            answer = localized_refusal(detected_lang, abstention_reason)
            citations = []
            abstained = True
        else:
            t_gen = time.perf_counter()
            gen = await self.llm.generate(
                query=request.query,
                chunks=chunks,
                language=detected_lang,
            )
            spans.append(
                SpanTiming(
                    name="llm_generate",
                    latency_ms=round((time.perf_counter() - t_gen) * 1000.0, 3),
                    metadata={
                        "provider": self.settings.llm_provider,
                        "tokens_in": gen.tokens_in,
                        "tokens_out": gen.tokens_out,
                    },
                )
            )
            tokens_in = gen.tokens_in
            tokens_out = gen.tokens_out
            cost_usd = gen.estimated_cost_usd

            t_ver = time.perf_counter()
            ver = verify_citations(
                answer=gen.answer,
                raw_citations=gen.citations,
                retrieved_chunks=chunks,
                abstained=gen.abstained,
                language=detected_lang,
            )
            spans.append(
                SpanTiming(
                    name="citation_verify",
                    latency_ms=round((time.perf_counter() - t_ver) * 1000.0, 3),
                    metadata={
                        "verified": ver.verified_count,
                        "stripped": ver.stripped_count,
                        "failed_closed": ver.abstained and not gen.abstained,
                    },
                )
            )
            answer = ver.answer
            citations = ver.citations
            abstained = ver.abstained
            abstention_reason = ver.abstention_reason

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        top_chunk_ids = [c.chunk_id for c in chunks]

        if persist_trace:
            await self.tracer.record_trace(
                trace_id=trace_id,
                channel=request.channel,
                language=detected_lang,
                query=request.query,
                strategy=request.strategy,
                spans=spans,
                top_chunk_ids=top_chunk_ids,
                rerank_top_score=top_score,
                abstained=abstained,
                abstention_reason=abstention_reason,
                total_latency_ms=total_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                estimated_cost_usd=cost_usd,
            )
            await self._persist_db_trace(
                trace_id=trace_id,
                channel=request.channel,
                language=detected_lang,
                query=request.query,
                strategy=request.strategy,
                top_chunk_ids=top_chunk_ids,
                rerank_top_score=top_score,
                abstained=abstained,
                latency_ms=total_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                estimated_cost_usd=cost_usd,
            )

        return AskResponse(
            trace_id=trace_id,
            query=request.query,
            detected_language=detected_lang,
            strategy=request.strategy,
            answer=answer,
            citations=citations,
            abstained=abstained,
            abstention_reason=abstention_reason,
            rerank_top_score=round(top_score, 6),
            abstention_tau=self.settings.abstention_tau,
            retrieved_chunks=chunks,
            spans=spans,
            total_latency_ms=total_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            estimated_cost_usd=cost_usd,
            disclaimer=DEMO_DISCLAIMER,
        )

    async def _persist_db_trace(
        self,
        *,
        trace_id: str,
        channel: str,
        language: str,
        query: str,
        strategy: str,
        top_chunk_ids: list[str],
        rerank_top_score: float,
        abstained: bool,
        latency_ms: float,
        tokens_in: int,
        tokens_out: int,
        estimated_cost_usd: float,
    ) -> None:
        async with self._session_factory() as session:
            session.add(
                QueryTraceORM(
                    trace_id=trace_id,
                    channel=channel,
                    language=language,
                    query_hash=hash_query(query),
                    strategy=strategy,
                    top_chunk_ids_json=json.dumps(top_chunk_ids),
                    rerank_top_score=float(rerank_top_score),
                    abstained=abstained,
                    latency_ms=float(latency_ms),
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    estimated_cost_usd=float(estimated_cost_usd),
                    created_at=datetime.now(UTC),
                )
            )
            await session.commit()

    async def recent_traces(self, limit: int = 30) -> list[TraceSummary]:
        """Return latest privacy-preserving trace summaries from DB."""
        async with self._session_factory() as session:
            stmt = select(QueryTraceORM).order_by(desc(QueryTraceORM.created_at)).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
        return [
            TraceSummary(
                trace_id=r.trace_id,
                channel=r.channel,  # type: ignore[arg-type]
                language=r.language,
                query_hash=r.query_hash,
                strategy=r.strategy,
                top_chunk_ids=json.loads(r.top_chunk_ids_json),
                rerank_top_score=r.rerank_top_score,
                abstained=r.abstained,
                latency_ms=r.latency_ms,
                tokens_in=r.tokens_in,
                tokens_out=r.tokens_out,
                estimated_cost_usd=r.estimated_cost_usd,
                created_at=r.created_at,
            )
            for r in rows
        ]
