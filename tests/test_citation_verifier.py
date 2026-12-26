"""Tests for deterministic fail-closed post-generation citation verifier."""

from __future__ import annotations

from qazaqrag.generation.verifier import verify_citations
from qazaqrag.schemas import Citation, RetrievedChunk


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="labor_code__lc88_annual_leave__core_norm__en",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            language="en",
            article_ref="LC-RK Art. 88 §1",
            title="Paid Annual Labor Leave Entitlement — Core Statutory Rule & Scope",
            text=(
                "[Kazakhstan Labor Code | LC-RK Art. 88 §1] Paid Annual Labor Leave Entitlement "
                "(Core Statutory Rule & Scope): Article 88 guarantees a minimum basic paid annual "
                "labor leave of 24 calendar days per working year."
            ),
            score=0.91,
            rerank_score=0.91,
            rank=1,
        )
    ]


def test_verified_verbatim_citation_passes() -> None:
    chunks = _sample_chunks()
    raw = [
        Citation(
            chunk_id="labor_code__lc88_annual_leave__core_norm__en",
            article_ref="LC-RK Art. 88 §1",
            quote=(
                "Article 88 guarantees a minimum basic paid annual labor leave "
                "of 24 calendar days"
            ),
            verified=False,
        )
    ]
    res = verify_citations(
        answer="Minimum annual leave is 24 calendar days.",
        raw_citations=raw,
        retrieved_chunks=chunks,
        abstained=False,
        language="en",
    )
    assert res.abstained is False
    assert res.verified_count == 1
    assert res.stripped_count == 0
    assert res.citations[0].verified is True


def test_hallucinated_chunk_id_fails_closed_to_abstention() -> None:
    chunks = _sample_chunks()
    raw = [
        Citation(
            chunk_id="labor_code__lc999_fake__core_norm__en",
            article_ref="LC-RK Art. 999",
            quote=(
                "Article 88 guarantees a minimum basic paid annual labor leave "
                "of 24 calendar days"
            ),
            verified=False,
        )
    ]
    res = verify_citations(
        answer="Hallucinated answer",
        raw_citations=raw,
        retrieved_chunks=chunks,
        abstained=False,
        language="en",
    )
    assert res.abstained is True
    assert res.abstention_reason == "citation_verification_failed"
    assert res.citations == []
    assert res.stripped_count == 1


def test_hallucinated_quote_fails_closed_to_abstention() -> None:
    chunks = _sample_chunks()
    raw = [
        Citation(
            chunk_id="labor_code__lc88_annual_leave__core_norm__en",
            article_ref="LC-RK Art. 88 §1",
            quote="Employees are guaranteed 60 calendar days of paid leave every quarter.",
            verified=False,
        )
    ]
    res = verify_citations(
        answer="Employees get 60 days.",
        raw_citations=raw,
        retrieved_chunks=chunks,
        abstained=False,
        language="ru",
    )
    assert res.abstained is True
    assert res.abstention_reason == "citation_verification_failed"
    assert "Извините" in res.answer
    assert res.citations == []


def test_mixed_valid_and_invalid_citations_strips_only_invalid() -> None:
    chunks = _sample_chunks()
    raw = [
        Citation(
            chunk_id="labor_code__lc88_annual_leave__core_norm__en",
            article_ref="LC-RK Art. 88 §1",
            quote="minimum basic paid annual labor leave of 24 calendar days",
            verified=False,
        ),
        Citation(
            chunk_id="labor_code__lc88_annual_leave__core_norm__en",
            article_ref="LC-RK Art. 88 §1",
            quote="completely fabricated quote not in text",
            verified=False,
        ),
    ]
    res = verify_citations(
        answer="Minimum annual leave is 24 calendar days.",
        raw_citations=raw,
        retrieved_chunks=chunks,
        abstained=False,
        language="en",
    )
    assert res.abstained is False
    assert res.verified_count == 1
    assert res.stripped_count == 1
    assert len(res.citations) == 1
