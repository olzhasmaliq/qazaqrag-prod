"""Tests for FastAPI endpoints, Prometheus metrics, Bearer auth, rate limiting, and Console UI."""

from __future__ import annotations

from pathlib import Path

import httpx

from qazaqrag.api.main import create_app
from qazaqrag.config import Settings

CORPUS_PATH = Path("data/corpus/kz_public_docs.jsonl")


async def _make_client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_console_ui_has_zero_inline_onclick_and_disclaimer(tmp_path: Path) -> None:
    cfg = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'ui.db'}",
        corpus_path=CORPUS_PATH,
        trace_log_path=tmp_path / "traces.jsonl",
        dev_mode=True,
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app), await _make_client(app) as client:
        resp = await client.get("/")
        assert resp.status_code == 200
        html = resp.text
        assert "onclick=" not in html.lower()
        assert "Not legal or HR advice" in html
        assert "QazaqRAG-Prod" in html


async def test_health_ask_retrieve_traces_and_metrics(tmp_path: Path) -> None:
    cfg = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api.db'}",
        corpus_path=CORPUS_PATH,
        trace_log_path=tmp_path / "traces.jsonl",
        dev_mode=True,
        rate_limit_per_min=50,
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app), await _make_client(app) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["indexed_chunks"] >= 1000
        assert hdata["langfuse_mode"] == "jsonl_fallback"

        ret = await client.post(
            "/retrieve",
            json={
                "query": "What is the normal weekly working hours limit in Kazakhstan?",
                "strategy": "hybrid_rrf",
                "top_k": 5,
            },
        )
        assert ret.status_code == 200
        rdata = ret.json()
        assert len(rdata["chunks"]) == 5
        assert any("lc68_working_hours" in c["chunk_id"] for c in rdata["chunks"])

        ask_ok = await client.post(
            "/ask",
            json={
                "query": "How many days of paid annual leave does Article 88 guarantee?",
                "strategy": "hybrid_rerank",
                "top_k": 5,
            },
        )
        assert ask_ok.status_code == 200
        adata = ask_ok.json()
        assert adata["abstained"] is False
        assert len(adata["citations"]) >= 1
        assert all(c["verified"] for c in adata["citations"])

        ask_trap = await client.post(
            "/ask",
            json={
                "query": "How do I bake a chocolate lava cake in a convection oven?",
                "strategy": "hybrid_rerank",
                "top_k": 5,
            },
        )
        assert ask_trap.status_code == 200
        tdata = ask_trap.json()
        assert tdata["abstained"] is True
        assert tdata["tokens_in"] == 0

        traces = await client.get("/traces/recent?limit=10")
        assert traces.status_code == 200
        tr_rows = traces.json()
        assert len(tr_rows) == 2
        assert len(tr_rows[0]["query_hash"]) == 64

        metrics = await client.get("/metrics")
        assert metrics.status_code == 200
        assert "qazaqrag_requests_total 2" in metrics.text
        assert "qazaqrag_abstentions_total 1" in metrics.text
        assert "qazaqrag_request_latency_ms_bucket" in metrics.text


async def test_bearer_auth_and_rate_limit(tmp_path: Path) -> None:
    cfg = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sec.db'}",
        corpus_path=CORPUS_PATH,
        trace_log_path=tmp_path / "traces.jsonl",
        dev_mode=False,
        api_key="super-secret-test-key",
        rate_limit_per_min=2,
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app), await _make_client(app) as client:
        # Missing auth -> 401
        r_unauth = await client.post(
            "/ask",
            json={"query": "What is the probation limit in Kazakhstan?"},
        )
        assert r_unauth.status_code == 401

        # Wrong key -> 401
        r_bad = await client.post(
            "/ask",
            headers={"Authorization": "Bearer wrong-key"},
            json={"query": "What is the probation limit in Kazakhstan?"},
        )
        assert r_bad.status_code == 401

        # Valid Bearer key -> 200 (2 requests allowed)
        headers = {"Authorization": "Bearer super-secret-test-key"}
        for _ in range(2):
            r_ok = await client.post(
                "/ask",
                headers=headers,
                json={"query": "What is the probation limit in Kazakhstan?"},
            )
            assert r_ok.status_code == 200

        # 3rd request within 60s -> 429 Too Many Requests
        r_429 = await client.post(
            "/ask",
            headers=headers,
            json={"query": "What is the probation limit in Kazakhstan?"},
        )
        assert r_429.status_code == 429
        assert "retry-after" in {k.lower() for k in r_429.headers}
