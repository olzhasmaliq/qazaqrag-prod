"""Tests for trilingual retrieval, RRF fusion, reranking, morphology, and abstention calibration."""

from __future__ import annotations

from pathlib import Path

import pytest

from qazaqrag.config import Settings
from qazaqrag.db.ingest import count_indexed_chunks, ingest_corpus
from qazaqrag.db.models import create_async_db_engine
from qazaqrag.pipeline import QazaqRAGPipeline
from qazaqrag.retrieval.calibration import calibrate_abstention_threshold
from qazaqrag.retrieval.embeddings import MockHashEmbedder
from qazaqrag.retrieval.retriever import detect_language
from qazaqrag.schemas import AskRequest, RetrieveRequest

CORPUS_PATH = Path("data/corpus/kz_public_docs.jsonl")


@pytest.fixture
async def indexed_pipeline(tmp_path: Path):
    db_file = tmp_path / "test_rag.db"
    trace_log = tmp_path / "traces.jsonl"
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{db_file}",
        corpus_path=CORPUS_PATH,
        embedding_dim=256,
        embedding_provider="mock",
        reranker_provider="mock",
        llm_provider="mock",
        abstention_tau=0.42,
        trace_log_path=trace_log,
    )
    engine = create_async_db_engine(settings.database_url)
    embedder = MockHashEmbedder(dim=256)
    stats = await ingest_corpus(engine, CORPUS_PATH, embedder)
    assert stats["total"] >= 1000
    assert stats["upserted"] == stats["total"]
    # Second ingest must be idempotent (0 upserted)
    stats_second = await ingest_corpus(engine, CORPUS_PATH, embedder)
    assert stats_second["upserted"] == 0
    assert await count_indexed_chunks(engine) == stats["total"]

    pipeline = QazaqRAGPipeline(engine=engine, settings=settings, embedder=embedder)
    yield pipeline
    await engine.dispose()


def test_trilingual_language_detection() -> None:
    assert detect_language("ҚР Еңбек кодексі бойынша демалыс неше күн?") == "kz"
    assert detect_language("Какой максимальный испытательный срок по Трудовому кодексу?") == "ru"
    assert detect_language("How do I become an Astana Hub participant?") == "en"


def test_abstention_calibration_picks_margin_midpoint() -> None:
    scores = [0.82, 0.76, 0.68, 0.61, 0.25, 0.19, 0.12]
    labels = [False, False, False, False, True, True, True]
    res = calibrate_abstention_threshold(scores, labels)
    assert res.calibration_f1 == 1.0
    assert 0.26 <= res.tau <= 0.60


async def test_all_four_strategies_retrieve_trilingual(indexed_pipeline: QazaqRAGPipeline) -> None:
    queries = [
        (
            "en",
            "What is the minimum paid annual labor leave in Kazakhstan?",
            "lc88_annual_leave",
        ),
        (
            "ru",
            "Какой срок уведомления при увольнении по собственному желанию?",
            "lc56_resignation",
        ),
        (
            "kz",
            "ЭЦҚ кілттерін онлайн биометрия арқылы қалай алуға болады?",
            "egov01_eds_renewal",
        ),
    ]
    for lang, q, expected_slug in queries:
        for strategy in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
            res = await indexed_pipeline.retrieve_only(
                RetrieveRequest(query=q, strategy=strategy, top_k=5)  # type: ignore[arg-type]
            )
            assert res.detected_language == lang
            assert len(res.chunks) >= 1
            if strategy == "hybrid_rerank":
                assert any(expected_slug in c.chunk_id for c in res.chunks), (
                    f"Expected {expected_slug} in top-5 for {lang} query: {q}"
                )


async def test_kazakh_agglutinative_morphology_dense_and_hybrid(
    indexed_pipeline: QazaqRAGPipeline,
) -> None:
    # Inflected Kazakh terms ("сынақ мерзімінің ұзақтығы", "басшыларына")
    query = "Ұйым басшыларына сынақ мерзімінің ең ұзақ шегі қанша ай?"
    resp = await indexed_pipeline.ask(
        AskRequest(query=query, strategy="hybrid_rerank", top_k=5),
        persist_trace=False,
    )
    assert resp.detected_language == "kz"
    assert not resp.abstained
    assert any("lc36_probation" in c.chunk_id for c in resp.retrieved_chunks)
    assert len(resp.citations) >= 1
    assert all(c.verified for c in resp.citations)


async def test_out_of_scope_query_abstains_with_zero_llm_tokens(
    indexed_pipeline: QazaqRAGPipeline,
) -> None:
    out_of_scope = [
        ("en", "What is the recipe for authentic Neapolitan pizza dough?"),
        ("ru", "Какая погода завтра будет в Токио и сколько стоит билет на футбол?"),
        ("kz", "Марс планетасындағы орташа температура мен галактикалар саны қанша?"),
    ]
    for expected_lang, q in out_of_scope:
        resp = await indexed_pipeline.ask(
            AskRequest(query=q, strategy="hybrid_rerank", top_k=5),
            persist_trace=False,
        )
        assert resp.detected_language == expected_lang
        assert resp.abstained is True
        assert resp.citations == []
        assert resp.tokens_in == 0
        assert resp.tokens_out == 0
        assert not any(s.name == "llm_generate" for s in resp.spans)
