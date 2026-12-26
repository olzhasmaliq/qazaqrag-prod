"""Langfuse parent/child span tracer with automatic structured JSONL local fallback."""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from qazaqrag.config import Settings
from qazaqrag.schemas import SpanTiming


def hash_query(query: str) -> str:
    """Return privacy-preserving SHA-256 hex digest of normalized user query."""
    return hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()


class RAGTracer:
    """Records parent RAG traces and per-stage child spans to Langfuse or local JSONL.

    When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured, dispatches
    traces and spans to the Langfuse Ingestion API (`/api/public/ingestion`).
    When unset (or if cloud dispatch fails), seamlessly writes structured JSONL to
    `settings.trace_log_path` so local dev and CI never fail.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mode: str = "cloud" if settings.langfuse_enabled else "jsonl_fallback"
        self.trace_log_path: Path = settings.trace_log_path

    def new_trace_id(self) -> str:
        """Generate a unique trace identifier."""
        return uuid.uuid4().hex

    def _build_jsonl_record(
        self,
        trace_id: str,
        channel: str,
        language: str,
        query_hash: str,
        strategy: str,
        spans: list[SpanTiming],
        top_chunk_ids: list[str],
        rerank_top_score: float,
        abstained: bool,
        abstention_reason: str | None,
        total_latency_ms: float,
        tokens_in: int,
        tokens_out: int,
        estimated_cost_usd: float,
    ) -> dict[str, Any]:
        return {
            "trace_id": trace_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "mode": self.mode,
            "channel": channel,
            "language": language,
            "query_hash": query_hash,
            "strategy": strategy,
            "top_chunk_ids": top_chunk_ids,
            "rerank_top_score": round(rerank_top_score, 6),
            "abstained": abstained,
            "abstention_reason": abstention_reason,
            "total_latency_ms": round(total_latency_ms, 3),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "estimated_cost_usd": estimated_cost_usd,
            "spans": [s.model_dump() for s in spans],
        }

    def _write_local_jsonl(self, record: dict[str, Any]) -> None:
        self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def _dispatch_langfuse(self, record: dict[str, Any]) -> bool:
        """Send parent trace + child span events to Langfuse public ingestion endpoint."""
        pub = self.settings.langfuse_public_key
        sec = self.settings.langfuse_secret_key
        if not pub or not sec:
            return False

        now_iso = record["timestamp"]
        trace_id = record["trace_id"]
        batch: list[dict[str, Any]] = [
            {
                "id": uuid.uuid4().hex,
                "type": "trace-create",
                "timestamp": now_iso,
                "body": {
                    "id": trace_id,
                    "name": f"qazaqrag_{record['strategy']}",
                    "metadata": {
                        "channel": record["channel"],
                        "language": record["language"],
                        "query_hash": record["query_hash"],
                        "abstained": record["abstained"],
                        "abstention_reason": record["abstention_reason"],
                        "rerank_top_score": record["rerank_top_score"],
                        "top_chunk_ids": record["top_chunk_ids"],
                        "total_latency_ms": record["total_latency_ms"],
                        "tokens_in": record["tokens_in"],
                        "tokens_out": record["tokens_out"],
                        "estimated_cost_usd": record["estimated_cost_usd"],
                    },
                },
            }
        ]

        for span in record["spans"]:
            batch.append(
                {
                    "id": uuid.uuid4().hex,
                    "type": "span-create",
                    "timestamp": now_iso,
                    "body": {
                        "id": uuid.uuid4().hex,
                        "traceId": trace_id,
                        "name": span["name"],
                        "metadata": {
                            "latency_ms": span["latency_ms"],
                            **span.get("metadata", {}),
                        },
                    },
                }
            )

        token = base64.b64encode(f"{pub}:{sec}".encode()).decode("ascii")
        url = f"{self.settings.langfuse_host.rstrip('/')}/api/public/ingestion"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    url,
                    json={"batch": batch},
                    headers={
                        "Authorization": f"Basic {token}",
                        "Content-Type": "application/json",
                    },
                )
                return 200 <= resp.status_code < 300
        except Exception:  # noqa: BLE001 — observability must never crash serving path
            return False

    async def record_trace(
        self,
        *,
        trace_id: str,
        channel: str,
        language: str,
        query: str,
        strategy: str,
        spans: list[SpanTiming],
        top_chunk_ids: list[str],
        rerank_top_score: float,
        abstained: bool,
        abstention_reason: str | None,
        total_latency_ms: float,
        tokens_in: int,
        tokens_out: int,
        estimated_cost_usd: float,
    ) -> dict[str, Any]:
        """Record full parent trace and child spans to Langfuse (if configured) or JSONL."""
        q_hash = hash_query(query)
        record = self._build_jsonl_record(
            trace_id=trace_id,
            channel=channel,
            language=language,
            query_hash=q_hash,
            strategy=strategy,
            spans=spans,
            top_chunk_ids=top_chunk_ids,
            rerank_top_score=rerank_top_score,
            abstained=abstained,
            abstention_reason=abstention_reason,
            total_latency_ms=total_latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            estimated_cost_usd=estimated_cost_usd,
        )

        sent_cloud = False
        if self.settings.langfuse_enabled:
            sent_cloud = await self._dispatch_langfuse(record)
        if not sent_cloud:
            self._write_local_jsonl(record)
        return record
