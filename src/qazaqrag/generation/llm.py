"""Strict grounded JSON LLM generation (deterministic mock & OpenAI-compatible client)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from openai import AsyncOpenAI

from qazaqrag.config import Settings
from qazaqrag.retrieval.retriever import localized_refusal
from qazaqrag.schemas import Citation, Language, RetrievedChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

SYSTEM_PROMPT = """You are QazaqRAG-Prod, a strict grounded assistant over Kazakhstan Labor Code, \
eGov.kz public service guides, and Astana Hub legal/startup guides.

Rules:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT chunks.
2. Answer in the exact language requested (kz = Kazakh, ru = Russian, en = English).
3. Return strict JSON with schema:
   {"answer": "...", "citations": [{"chunk_id": "...", "article_ref": "...",
     "quote": "..."}], "abstained": false}
4. Every citation MUST use an exact `chunk_id` from CONTEXT and an exact verbatim
   substring `quote` copied character-for-character from that chunk's text.
5. If CONTEXT does not directly answer the question, set `"abstained": true`, return
   empty `citations`, and state that verified evidence is unavailable. Never invent
   articles, numbers, or citations.
"""


@dataclass(frozen=True)
class GenerationResult:
    """Raw structured output returned by the LLM before citation verification."""

    answer: str
    citations: list[Citation]
    abstained: bool
    tokens_in: int = 0
    tokens_out: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None


def _extract_verbatim_quote(chunk_text: str, max_chars: int = 240) -> str:
    """Extract a clean verbatim sentence or clause directly from chunk_text."""
    # Prefer the body after the header prefix '] ...: ' if present, still a strict substring
    body_start = chunk_text.find("): ")
    candidate = chunk_text[body_start + 3 :] if body_start != -1 else chunk_text
    sentences = _SENTENCE_SPLIT_RE.split(candidate.strip())
    first = sentences[0].strip() if sentences else ""
    quote = first if len(first) >= 20 else candidate.strip()
    if len(quote) > max_chars:
        quote = quote[:max_chars].rsplit(" ", 1)[0].strip()
    return quote


class GroundedLLM(ABC):
    """Abstract grounded JSON generator."""

    @abstractmethod
    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        language: Language,
    ) -> GenerationResult:
        """Generate a grounded JSON response strictly from `chunks`."""


class MockGroundedLLM(GroundedLLM):
    """Deterministic zero-key grounded generator for CI and offline testing."""

    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        language: Language,
    ) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer=localized_refusal(language),
                citations=[],
                abstained=True,
            )

        selected = chunks[:2]
        citations: list[Citation] = []
        answer_parts: list[str] = []

        for chunk in selected:
            quote = _extract_verbatim_quote(chunk.text)
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    article_ref=chunk.article_ref,
                    quote=quote,
                    title=chunk.title,
                    verified=True,
                )
            )
            answer_parts.append(f"[{chunk.article_ref}] {quote}")

        if language == "kz":
            prefix = "Ресми дерекқор нормаларына сәйкес: "
        elif language == "ru":
            prefix = "Согласно документам базы знаний: "
        else:
            prefix = "According to the indexed guides: "

        answer = prefix + " ".join(answer_parts)
        prompt_tokens = sum(len(c.text.split()) for c in chunks) + len(query.split()) + 80
        completion_tokens = len(answer.split()) + 24

        return GenerationResult(
            answer=answer,
            citations=citations,
            abstained=False,
            tokens_in=prompt_tokens,
            tokens_out=completion_tokens,
            estimated_cost_usd=0.0,
        )


class OpenAIGroundedLLM(GroundedLLM):
    """OpenAI-compatible JSON-mode generator (OpenAI, Gemini, Groq, DeepSeek, Ollama)."""

    # Conservative default pricing ($/1M tokens) for gpt-4o-mini class models
    INPUT_COST_PER_1M = 0.15
    OUTPUT_COST_PER_1M = 0.60

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.model = model
        self._client = AsyncOpenAI(
            api_key=api_key or "not-set",
            base_url=base_url,
            timeout=timeout_sec,
        )

    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        language: Language,
    ) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer=localized_refusal(language),
                citations=[],
                abstained=True,
            )

        context_blocks = [
            (
                f"CHUNK_ID: {c.chunk_id}\n"
                f"ARTICLE_REF: {c.article_ref}\n"
                f"TITLE: {c.title}\n"
                f"TEXT: {c.text}"
            )
            for c in chunks
        ]
        user_prompt = (
            f"TARGET_LANGUAGE: {language}\n"
            f"QUESTION: {query}\n\n"
            f"CONTEXT:\n" + "\n\n---\n\n".join(context_blocks)
        )

        try:
            completion = await self._client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_content = completion.choices[0].message.content or "{}"
            payload = json.loads(raw_content)
        except Exception as exc:  # noqa: BLE001 — fail closed on any provider/JSON failure
            return GenerationResult(
                answer=localized_refusal(language),
                citations=[],
                abstained=True,
                error=f"llm_provider_error: {type(exc).__name__}",
            )

        usage = completion.usage
        tokens_in = int(usage.prompt_tokens) if usage else 0
        tokens_out = int(usage.completion_tokens) if usage else 0
        cost = round(
            (tokens_in / 1_000_000.0) * self.INPUT_COST_PER_1M
            + (tokens_out / 1_000_000.0) * self.OUTPUT_COST_PER_1M,
            8,
        )

        abstained = bool(payload.get("abstained", False))
        answer = str(payload.get("answer", "")).strip()
        raw_citations = payload.get("citations", [])
        citations: list[Citation] = []
        if isinstance(raw_citations, list):
            for item in raw_citations:
                if not isinstance(item, dict):
                    continue
                citations.append(
                    Citation(
                        chunk_id=str(item.get("chunk_id", "")).strip(),
                        article_ref=str(item.get("article_ref", "")).strip(),
                        quote=str(item.get("quote", "")).strip(),
                        verified=False,
                    )
                )

        if abstained or not answer:
            return GenerationResult(
                answer=answer or localized_refusal(language),
                citations=[],
                abstained=True,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                estimated_cost_usd=cost,
            )

        return GenerationResult(
            answer=answer,
            citations=citations,
            abstained=False,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            estimated_cost_usd=cost,
        )


def build_llm(settings: Settings) -> GroundedLLM:
    """Instantiate configured grounded LLM generator."""
    if settings.llm_provider == "openai":
        return OpenAIGroundedLLM(
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )
    return MockGroundedLLM()
