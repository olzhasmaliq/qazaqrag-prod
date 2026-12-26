"""Deterministic fail-closed post-generation citation verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass

from qazaqrag.retrieval.retriever import localized_refusal
from qazaqrag.schemas import Citation, Language, RetrievedChunk

_WS_RE = re.compile(r"\s+")


def _normalize(value: str) -> str:
    return _WS_RE.sub(" ", value).strip().lower()


@dataclass(frozen=True)
class VerificationResult:
    """Result of deterministic chunk-ID + verbatim quote verification."""

    answer: str
    citations: list[Citation]
    abstained: bool
    abstention_reason: str | None
    stripped_count: int
    verified_count: int


def verify_citations(
    answer: str,
    raw_citations: list[Citation],
    retrieved_chunks: list[RetrievedChunk],
    abstained: bool,
    language: Language,
    min_quote_chars: int = 10,
) -> VerificationResult:
    """Verify every citation against retrieved Top-K chunks; fail closed if none verify.

    Checks for each citation:
    1. `chunk_id` MUST exist in `retrieved_chunks`.
    2. `quote` MUST be >= `min_quote_chars` and MUST match a normalized verbatim substring
       inside that chunk's `text` (or `title + ' ' + text`).

    Unverified citations are stripped. If the LLM returned `abstained=False` yet zero
    citations pass verification, fails closed to `abstained=True`.
    """
    if abstained:
        return VerificationResult(
            answer=answer or localized_refusal(language),
            citations=[],
            abstained=True,
            abstention_reason="llm_abstained",
            stripped_count=len(raw_citations),
            verified_count=0,
        )

    chunk_map = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    verified: list[Citation] = []
    seen_keys: set[tuple[str, str]] = set()
    stripped = 0

    for cit in raw_citations:
        chunk = chunk_map.get(cit.chunk_id)
        if chunk is None:
            stripped += 1
            continue

        norm_quote = _normalize(cit.quote)
        if len(norm_quote) < min_quote_chars:
            stripped += 1
            continue

        norm_haystack = _normalize(f"{chunk.title} {chunk.text}")
        if norm_quote not in norm_haystack:
            stripped += 1
            continue

        dedup_key = (chunk.chunk_id, norm_quote)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        verified.append(
            Citation(
                chunk_id=chunk.chunk_id,
                article_ref=chunk.article_ref,
                quote=cit.quote.strip(),
                title=chunk.title,
                verified=True,
            )
        )

    if not verified:
        return VerificationResult(
            answer=localized_refusal(language),
            citations=[],
            abstained=True,
            abstention_reason="citation_verification_failed",
            stripped_count=stripped,
            verified_count=0,
        )

    return VerificationResult(
        answer=answer,
        citations=verified,
        abstained=False,
        abstention_reason=None,
        stripped_count=stripped,
        verified_count=len(verified),
    )
