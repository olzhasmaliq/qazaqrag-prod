"""Tests for Langfuse JSONL fallback tracing and aiogram 3 Telegram bot service."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from qazaqrag.api.main import create_app
from qazaqrag.bot.telegram_bot import (
    SAMPLE_QUESTIONS,
    START_MESSAGE,
    TelegramRAGService,
    build_start_keyboard,
    format_ask_response_for_telegram,
)
from qazaqrag.config import Settings
from qazaqrag.schemas import AskResponse, Citation

CORPUS_PATH = Path("data/corpus/kz_public_docs.jsonl")


async def test_langfuse_jsonl_fallback_records_all_spans_without_raw_query(
    tmp_path: Path,
) -> None:
    trace_file = tmp_path / "logs" / "traces.jsonl"
    cfg = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'trace.db'}",
        corpus_path=CORPUS_PATH,
        trace_log_path=trace_file,
        dev_mode=True,
    )
    app = create_app(cfg)
    raw_query = "Какой максимальный срок вахты по статье 135 Трудового кодекса?"
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        resp = await client.post(
            "/ask",
            json={"query": raw_query, "strategy": "hybrid_rerank", "channel": "api"},
        )
        assert resp.status_code == 200

    assert trace_file.exists()
    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    entry = lines[0]
    assert entry["mode"] == "jsonl_fallback"
    assert raw_query not in json.dumps(entry, ensure_ascii=False)
    assert len(entry["query_hash"]) == 64

    span_names = {s["name"] for s in entry["spans"]}
    expected_spans = {
        "embed_query",
        "dense_hnsw",
        "bm25_lexical",
        "rrf_fusion",
        "rerank",
        "abstention_gate",
        "llm_generate",
        "citation_verify",
    }
    assert expected_spans.issubset(span_names)


def test_telegram_start_keyboard_and_formatting() -> None:
    kb = build_start_keyboard()
    assert len(kb.inline_keyboard) == 3
    assert set(SAMPLE_QUESTIONS.keys()) == {"sample:kz", "sample:ru", "sample:en"}
    assert "Not legal or HR advice" in START_MESSAGE

    grounded = AskResponse(
        trace_id="abc123",
        query="Annual leave days?",
        detected_language="en",
        strategy="hybrid_rerank",
        answer="Minimum basic paid annual leave is 24 calendar days.",
        citations=[
            Citation(
                chunk_id="labor_code__lc88_annual_leave__core_norm__en",
                article_ref="LC-RK Art. 88 §1",
                quote="Article 88 guarantees a minimum basic paid annual labor leave of 24 days.",
                title="Annual Leave",
                verified=True,
            )
        ],
        abstained=False,
        rerank_top_score=0.81,
        abstention_tau=0.42,
        retrieved_chunks=[],
        spans=[],
        total_latency_ms=12.4,
        disclaimer="Demo",
    )
    msg_ok = format_ask_response_for_telegram(grounded)
    assert "LC-RK Art. 88 §1" in msg_ok
    assert "Verified Citations" in msg_ok
    assert "12.4ms" in msg_ok

    abstained = grounded.model_copy(
        update={
            "abstained": True,
            "abstention_reason": "below_tau_threshold",
            "citations": [],
            "rerank_top_score": 0.14,
        }
    )
    msg_abs = format_ask_response_for_telegram(abstained)
    assert "Abstained" in msg_abs
    assert "below_tau_threshold" in msg_abs


async def test_telegram_service_end_to_end_and_per_user_rate_limit(tmp_path: Path) -> None:
    cfg = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'bot.db'}",
        corpus_path=CORPUS_PATH,
        trace_log_path=tmp_path / "bot_traces.jsonl",
        dev_mode=True,
        api_base_url="http://testserver",
        bot_rate_limit_per_min=2,
    )
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        service = TelegramRAGService(settings=cfg, http_client=client)

        r1 = await service.handle_user_query(
            user_id=1001,
            query_text="How long is the Astana Hub C3 work visa valid?",
        )
        assert "Verified Citations" in r1

        r2 = await service.handle_user_query(
            user_id=1001,
            query_text="What is the recipe for sushi rice?",
        )
        assert "Abstained" in r2

        # 3rd message from same user triggers per-user rate limit
        r3 = await service.handle_user_query(
            user_id=1001,
            query_text="How many annual leave days in Kazakhstan?",
        )
        assert "Rate limit reached" in r3

        # Different user is NOT blocked
        r_other = await service.handle_user_query(
            user_id=2002,
            query_text="How many annual leave days in Kazakhstan?",
        )
        assert "Verified Citations" in r_other
