"""4-stage Hybrid Retrieval: Dense HNSW, Lexical BM25/tsvector, RRF (k=60), Reranker, Abstention."""

from __future__ import annotations

import math
import re
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass

import httpx
import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from qazaqrag.config import Settings
from qazaqrag.db.models import format_pgvector, parse_embedding
from qazaqrag.retrieval.embeddings import Embedder
from qazaqrag.schemas import Language, RetrievalStrategy, RetrievedChunk, SourceType, SpanTiming

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁәғқңөұүһіӘҒҚҢӨҰҮҺІ0-9]+")
_KZ_SPECIFIC_RE = re.compile(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]")
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁәғқңөұүһіӘҒҚҢӨҰҮҺІ]")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")

KZ_STOPWORDS = frozenset(
    {
        "және", "мен", "бен", "пен", "үшін", "туралы", "бойынша", "немесе", "бар", "жоқ",
        "бұл", "сол", "осы", "бір", "болып", "болады", "керек", "тиіс", "қалай", "қанша",
        "қайда", "қашан", "не", "кім", "деп", "да", "де", "та", "те", "ма", "ме", "ба", "бе",
        "па", "пе", "ғана", "дейін", "кейін", "ішінде", "арқылы", "кезінде", "қазақстан",
        "республикасы", "қр", "ең", "неше", "қай", "қандай",
    }
)

RU_STOPWORDS = frozenset(
    {
        "и", "в", "во", "на", "с", "со", "к", "ко", "по", "о", "об", "от", "до", "за", "из",
        "для", "при", "или", "ли", "не", "но", "а", "как", "что", "где", "когда", "сколько",
        "какой", "какие", "какая", "бы", "же", "это", "этот", "эта", "эти", "если",
        "можно", "нужно", "надо", "есть", "быть", "через", "после", "перед", "рк",
        "казахстан", "казахстане", "казахстана",
    }
)

EN_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of", "with", "by",
        "from", "as", "is", "are", "was", "were", "be", "been", "can", "may", "must", "do",
        "does", "did", "how", "what", "when", "where", "who", "which", "much", "many", "long",
        "if", "it", "this", "that", "these", "those", "under", "about", "kazakhstan", "kz",
    }
)

ALL_STOPWORDS = KZ_STOPWORDS | RU_STOPWORDS | EN_STOPWORDS

KZ_HINT_WORDS = frozenset(
    {
        "қалай", "қанша", "керек", "туралы", "бойынша", "болады", "жұмыс", "демалыс",
        "шарт", "құжат", "тіркеу", "қатысушы", "жалақы", "үстеме", "сынақ", "мерзім",
        "бала", "емхана", "куәлік", "виза", "есеп", "өтініш",
    }
)


def detect_language(query: str) -> Language:
    """Detect whether a user query is Kazakh ('kz'), Russian ('ru'), or English ('en')."""
    if _KZ_SPECIFIC_RE.search(query):
        return "kz"
    tokens = {t.lower() for t in _TOKEN_RE.findall(query)}
    if tokens & KZ_HINT_WORDS:
        return "kz"
    if _CYRILLIC_RE.search(query):
        return "ru"
    return "en"


def tokenize_lexical(text_value: str, drop_stopwords: bool = True) -> list[str]:
    """Exact trilingual lexical tokenizer for BM25 (intentionally unstemmed for true ablation)."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text_value)]
    if not drop_stopwords:
        return [t for t in tokens if len(t) >= 2 or t.isdigit()]
    filtered = [t for t in tokens if (len(t) >= 2 or t.isdigit()) and t not in ALL_STOPWORDS]
    return filtered if filtered else [t for t in tokens if len(t) >= 2 or t.isdigit()]


def _stem_token(tok: str) -> str:
    """Lightweight language-agnostic morphological prefix stemmer for cross-encoder reranking."""
    if tok.isdigit() or len(tok) <= 4:
        return tok
    if len(tok) >= 7:
        return tok[:5]
    return tok[:4]


def _char_trigrams(tok: str) -> set[str]:
    padded = f"<{tok}>"
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def localized_refusal(language: Language, reason: str | None = None) -> str:
    """Return an explicit localized abstention message in KZ, RU, or EN."""
    if language == "kz":
        return (
            "Кешіріңіз, қолжетімді ресми дерекқорда (ҚР Еңбек кодексі, eGov.kz қызметтері, "
            "Astana Hub нұсқаулықтары) бұл сұраққа расталған жауап табылмады. "
            "Дәлсіз ақпарат бермеу үшін жүйе жауап беруден бас тартты."
        )
    if language == "ru":
        return (
            "Извините, в доступной базе документов (Трудовой кодекс РК, регламенты eGov.kz, "
            "руководства Astana Hub) нет подтвержденных сведений для ответа на этот запрос. "
            "Система воздержалась от ответа во избежание неточностей."
        )
    return (
        "Sorry, no verified evidence was found in the indexed corpus (Kazakhstan Labor Code, "
        "eGov.kz service guides, Astana Hub guides) to answer this question reliably. "
        "The system abstained to avoid ungrounded claims."
    )


class Reranker(ABC):
    """Abstract cross-encoder reranker producing calibrated relevance scores in [0.0, 1.0]."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        detected_language: Language | None = None,
    ) -> list[RetrievedChunk]:
        """Score and re-order candidates, returning Top-K with `rerank_score` populated."""


class MockCrossEncoderReranker(Reranker):
    """Deterministic cross-feature reranker for offline CI and low-RAM serving.

    Combines fine-grained query-to-chunk interaction signals:
    - Morphological prefix-stem & subword trigram coverage on title and body
    - Exact lexical & numeric/article-ref overlap
    - Dense semantic similarity from HNSW/cosine
    - Language consistency check
    Produces well-calibrated [0, 1] relevance scores separating in-domain vs out-of-scope queries.
    """

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        detected_language: Language | None = None,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        q_lang = detected_language or detect_language(query)
        q_tokens = tokenize_lexical(query, drop_stopwords=True)
        if not q_tokens:
            q_tokens = tokenize_lexical(query, drop_stopwords=False)
        q_stems = [_stem_token(t) for t in q_tokens]
        q_nums = set(_NUM_RE.findall(query))
        q_grams_by_tok = [_char_trigrams(t) for t in q_tokens]

        scored: list[tuple[float, RetrievedChunk]] = []
        for cand in candidates:
            title_tokens = tokenize_lexical(f"{cand.article_ref} {cand.title}", drop_stopwords=True)
            body_tokens = tokenize_lexical(cand.text, drop_stopwords=True)
            all_doc_tokens = set(title_tokens) | set(body_tokens)
            title_stems = {_stem_token(t) for t in title_tokens}
            all_doc_stems = {_stem_token(t) for t in all_doc_tokens}
            doc_grams: set[str] = set()
            for dt in all_doc_tokens:
                doc_grams.update(_char_trigrams(dt))

            # 1. Exact lexical coverage
            exact_hits = sum(1 for t in q_tokens if t in all_doc_tokens)
            exact_cov = exact_hits / max(len(q_tokens), 1)

            # 2. Morphological stem coverage (title weighted higher)
            stem_hits = sum(1 for s in q_stems if s in all_doc_stems)
            stem_cov = stem_hits / max(len(q_stems), 1)
            title_stem_hits = sum(1 for s in q_stems if s in title_stems)
            title_cov = title_stem_hits / max(len(q_stems), 1)

            # 3. Subword char-trigram token soft-match coverage (handles Kazakh agglutination)
            soft_matches = 0.0
            for qg in q_grams_by_tok:
                if not qg:
                    continue
                overlap = len(qg & doc_grams) / len(qg)
                if overlap >= 0.55:
                    soft_matches += overlap
            soft_cov = soft_matches / max(len(q_tokens), 1)

            # 4. Article / numeric anchor alignment
            doc_nums = set(_NUM_RE.findall(f"{cand.article_ref} {cand.text}"))
            num_bonus = 0.0
            if q_nums:
                num_hits = len(q_nums & doc_nums) / len(q_nums)
                num_bonus = 0.14 * num_hits

            # 5. Dense cosine & lexical saturation signals
            dense_sig = max(0.0, min(1.0, float(cand.dense_score or 0.0) * 1.45))
            lex_raw = max(0.0, float(cand.lexical_score or 0.0))
            lex_sig = lex_raw / (lex_raw + 7.5) if lex_raw > 0.0 else 0.0

            # 6. Raw cross-interaction score
            raw = (
                0.28 * stem_cov
                + 0.22 * soft_cov
                + 0.14 * exact_cov
                + 0.12 * title_cov
                + 0.14 * dense_sig
                + 0.10 * lex_sig
                + num_bonus
            )

            # Penalize if language mismatches or virtually zero content-word alignment
            if cand.language != q_lang:
                raw *= 0.45
            if stem_hits == 0 and soft_matches < 0.7:
                raw *= 0.30

            final_score = round(max(0.0, min(1.0, raw)), 6)
            scored.append((final_score, cand))

        scored.sort(key=lambda pair: (pair[0], pair[1].rrf_score or 0.0), reverse=True)
        reranked: list[RetrievedChunk] = []
        for rank_idx, (score, cand) in enumerate(scored[:top_k], start=1):
            reranked.append(
                cand.model_copy(
                    update={"score": score, "rerank_score": score, "rank": rank_idx}
                )
            )
        return reranked


class RemoteReranker(Reranker):
    """HTTP Cross-Encoder Reranker supporting Cohere, Jina, and TEI/Colab bge-reranker-v2-m3."""

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        if base_url:
            self.endpoint = base_url.rstrip("/")
        elif provider == "cohere":
            self.endpoint = "https://api.cohere.com/v2/rerank"
        elif provider == "jina":
            self.endpoint = "https://api.jina.ai/v1/rerank"
        else:
            raise ValueError(f"base_url is required for reranker provider '{provider}'")

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        detected_language: Language | None = None,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        docs = [f"{c.article_ref} {c.title}\n{c.text}" for c in candidates]
        if self.provider == "bge_reranker":
            payload: dict[str, object] = {"query": query, "texts": docs, "truncate": True}
            url = (
                self.endpoint
                if self.endpoint.endswith("/rerank")
                else f"{self.endpoint}/rerank"
            )
        else:
            payload = {
                "model": self.model,
                "query": query,
                "documents": docs,
                "top_n": min(top_k, len(candidates)),
            }
            url = self.endpoint

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        items = data["results"] if isinstance(data, dict) else data
        reranked: list[RetrievedChunk] = []
        for rank_idx, item in enumerate(items[:top_k], start=1):
            idx = int(item["index"])
            score = float(item.get("relevance_score", item.get("score", 0.0)))
            score = max(0.0, min(1.0, score))
            cand = candidates[idx]
            reranked.append(
                cand.model_copy(
                    update={
                        "score": round(score, 6),
                        "rerank_score": round(score, 6),
                        "rank": rank_idx,
                    }
                )
            )
        return reranked


def build_reranker(settings: Settings) -> Reranker:
    """Instantiate configured reranker provider."""
    if settings.reranker_provider == "mock":
        return MockCrossEncoderReranker()
    return RemoteReranker(
        provider=settings.reranker_provider,
        model=settings.reranker_model,
        base_url=settings.reranker_base_url,
        api_key=settings.reranker_api_key,
    )


@dataclass
class _CachedChunk:
    chunk_id: str
    doc_id: str
    source_type: SourceType
    language: Language
    article_ref: str
    title: str
    text: str
    tokens: list[str]
    tf: Counter[str]
    doc_len: int


class HybridRetriever:
    """Dual-backend Hybrid Retriever (PostgreSQL 16 pgvector HNSW + GIN or SQLite fallback)."""

    def __init__(
        self,
        engine: AsyncEngine,
        embedder: Embedder,
        reranker: Reranker,
        settings: Settings,
    ) -> None:
        self.engine = engine
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings
        self._is_postgres = engine.dialect.name == "postgresql"

        # In-memory index cache for SQLite fallback (invalidated if row count changes)
        self._cached_count: int = -1
        self._chunks: list[_CachedChunk] = []
        self._embeddings: np.ndarray | None = None
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0

    async def _ensure_memory_index(self) -> None:
        """Load SQLite corpus into compact numpy + BM25 structures for fast offline retrieval."""
        async with self.engine.connect() as conn:
            cnt_res = await conn.execute(text("SELECT COUNT(*) FROM corpus_chunks"))
            row_count = int(cnt_res.scalar_one())
            if row_count == self._cached_count and self._embeddings is not None:
                return

            rows = await conn.execute(
                text(
                    """
                    SELECT chunk_id, doc_id, source_type, language,
                           article_ref, title, content, embedding
                    FROM corpus_chunks
                    ORDER BY chunk_id
                    """
                )
            )
            fetched = rows.fetchall()

        chunks: list[_CachedChunk] = []
        vecs: list[list[float]] = []
        df: Counter[str] = Counter()
        total_len = 0

        for row in fetched:
            chunk_id, doc_id, source_type, lang, article_ref, title, content, emb_raw = row
            toks = tokenize_lexical(f"{article_ref} {title} {content}", drop_stopwords=True)
            tf = Counter(toks)
            for term in tf:
                df[term] += 1
            total_len += len(toks)
            chunks.append(
                _CachedChunk(
                    chunk_id=str(chunk_id),
                    doc_id=str(doc_id),
                    source_type=source_type,
                    language=lang,
                    article_ref=str(article_ref),
                    title=str(title),
                    text=str(content),
                    tokens=toks,
                    tf=tf,
                    doc_len=len(toks),
                )
            )
            vecs.append(parse_embedding(emb_raw))

        n_docs = max(len(chunks), 1)
        self._chunks = chunks
        self._embeddings = (
            np.asarray(vecs, dtype=np.float32)
            if vecs
            else np.zeros((0, self.embedder.dim), dtype=np.float32)
        )
        self._avgdl = max(total_len / n_docs, 1.0)
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self._cached_count = row_count

    async def _dense_search_postgres(
        self,
        q_vec: list[float],
        top_k: int,
        language: Language | None,
        source_type: SourceType | None,
    ) -> list[RetrievedChunk]:
        clauses: list[str] = []
        params: dict[str, object] = {
            "qvec": format_pgvector(q_vec),
            "k": top_k,
        }
        if language:
            clauses.append("language = :language")
            params["language"] = language
        if source_type:
            clauses.append("source_type = :source_type")
            params["source_type"] = source_type
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = text(
            f"""
            SELECT chunk_id, doc_id, source_type, language, article_ref, title, content,
                   1.0 - (embedding <=> CAST(:qvec AS vector)) AS dense_score
            FROM corpus_chunks
            {where_sql}
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :k
            """
        )
        async with self.engine.connect() as conn:
            rows = (await conn.execute(sql, params)).fetchall()
        results: list[RetrievedChunk] = []
        for rank_idx, row in enumerate(rows, start=1):
            score = round(float(row[7]), 6)
            results.append(
                RetrievedChunk(
                    chunk_id=str(row[0]),
                    doc_id=str(row[1]),
                    source_type=row[2],
                    language=row[3],
                    article_ref=str(row[4]),
                    title=str(row[5]),
                    text=str(row[6]),
                    score=score,
                    dense_score=score,
                    rank=rank_idx,
                )
            )
        return results

    async def _lexical_search_postgres(
        self,
        query: str,
        top_k: int,
        language: Language | None,
        source_type: SourceType | None,
    ) -> list[RetrievedChunk]:
        q_tokens = tokenize_lexical(query, drop_stopwords=True)
        if not q_tokens:
            return []
        ts_expr = " | ".join(q_tokens[:24])
        clauses = ["tsv @@ to_tsquery('simple', :tsq)"]
        params: dict[str, object] = {"tsq": ts_expr, "k": top_k}
        if language:
            clauses.append("language = :language")
            params["language"] = language
        if source_type:
            clauses.append("source_type = :source_type")
            params["source_type"] = source_type
        where_sql = " AND ".join(clauses)
        sql = text(
            f"""
            SELECT chunk_id, doc_id, source_type, language, article_ref, title, content,
                   ts_rank_cd(tsv, to_tsquery('simple', :tsq)) AS lex_score
            FROM corpus_chunks
            WHERE {where_sql}
            ORDER BY lex_score DESC
            LIMIT :k
            """
        )
        async with self.engine.connect() as conn:
            rows = (await conn.execute(sql, params)).fetchall()
        results: list[RetrievedChunk] = []
        for rank_idx, row in enumerate(rows, start=1):
            score = round(float(row[7]), 6)
            results.append(
                RetrievedChunk(
                    chunk_id=str(row[0]),
                    doc_id=str(row[1]),
                    source_type=row[2],
                    language=row[3],
                    article_ref=str(row[4]),
                    title=str(row[5]),
                    text=str(row[6]),
                    score=score,
                    lexical_score=score,
                    rank=rank_idx,
                )
            )
        return results

    async def _dense_search_memory(
        self,
        q_vec: list[float],
        top_k: int,
        language: Language | None,
        source_type: SourceType | None,
    ) -> list[RetrievedChunk]:
        await self._ensure_memory_index()
        if not self._chunks or self._embeddings is None or len(self._embeddings) == 0:
            return []

        q_arr = np.asarray(q_vec, dtype=np.float32)
        sims = self._embeddings @ q_arr

        indices = [
            i
            for i, c in enumerate(self._chunks)
            if (language is None or c.language == language)
            and (source_type is None or c.source_type == source_type)
        ]
        if not indices:
            return []

        scored = sorted(
            ((float(sims[i]), i) for i in indices),
            key=lambda x: x[0],
            reverse=True,
        )[:top_k]

        results: list[RetrievedChunk] = []
        for rank_idx, (score, idx) in enumerate(scored, start=1):
            c = self._chunks[idx]
            rounded = round(score, 6)
            results.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    source_type=c.source_type,
                    language=c.language,
                    article_ref=c.article_ref,
                    title=c.title,
                    text=c.text,
                    score=rounded,
                    dense_score=rounded,
                    rank=rank_idx,
                )
            )
        return results

    async def _lexical_search_memory(
        self,
        query: str,
        top_k: int,
        language: Language | None,
        source_type: SourceType | None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[RetrievedChunk]:
        await self._ensure_memory_index()
        q_tokens = tokenize_lexical(query, drop_stopwords=True)
        if not q_tokens or not self._chunks:
            return []

        scored: list[tuple[float, _CachedChunk]] = []
        for c in self._chunks:
            if language is not None and c.language != language:
                continue
            if source_type is not None and c.source_type != source_type:
                continue
            score = 0.0
            dl_norm = 1.0 - b + b * (c.doc_len / self._avgdl)
            for term in q_tokens:
                freq = c.tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * dl_norm)
            if score > 0.0:
                scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[RetrievedChunk] = []
        for rank_idx, (score, c) in enumerate(scored[:top_k], start=1):
            rounded = round(score, 6)
            results.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    source_type=c.source_type,
                    language=c.language,
                    article_ref=c.article_ref,
                    title=c.title,
                    text=c.text,
                    score=rounded,
                    lexical_score=rounded,
                    rank=rank_idx,
                )
            )
        return results

    def fuse_rrf(
        self,
        dense_chunks: list[RetrievedChunk],
        lexical_chunks: list[RetrievedChunk],
        top_k: int,
        rrf_k: int | None = None,
        alpha: float | None = None,
    ) -> list[RetrievedChunk]:
        """Weighted Reciprocal Rank Fusion (RRF) combining Dense and Lexical rankings."""
        k_val = rrf_k if rrf_k is not None else self.settings.rrf_k
        alpha_val = alpha if alpha is not None else self.settings.rrf_alpha

        by_id: dict[str, RetrievedChunk] = {}
        rrf_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        lex_scores: dict[str, float] = {}

        for rank_idx, chunk in enumerate(dense_chunks, start=1):
            by_id[chunk.chunk_id] = chunk
            dense_scores[chunk.chunk_id] = float(chunk.dense_score or chunk.score)
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                alpha_val / (k_val + rank_idx)
            )

        for rank_idx, chunk in enumerate(lexical_chunks, start=1):
            by_id.setdefault(chunk.chunk_id, chunk)
            lex_scores[chunk.chunk_id] = float(chunk.lexical_score or chunk.score)
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                (1.0 - alpha_val) / (k_val + rank_idx)
            )

        ranked_ids = sorted(
            rrf_scores.keys(),
            key=lambda cid: (rrf_scores[cid], dense_scores.get(cid, 0.0)),
            reverse=True,
        )[:top_k]

        fused: list[RetrievedChunk] = []
        for rank_idx, cid in enumerate(ranked_ids, start=1):
            base = by_id[cid]
            r_score = round(rrf_scores[cid], 6)
            fused.append(
                base.model_copy(
                    update={
                        "score": r_score,
                        "dense_score": dense_scores.get(cid),
                        "lexical_score": lex_scores.get(cid),
                        "rrf_score": r_score,
                        "rank": rank_idx,
                    }
                )
            )
        return fused

    async def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid_rerank",
        language: Language | None = None,
        source_type: SourceType | None = None,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], Language, list[SpanTiming]]:
        """Execute selected retrieval strategy and return (chunks, detected_language, spans)."""
        detected = language or detect_language(query)
        k_final = top_k or self.settings.final_top_k
        spans: list[SpanTiming] = []

        dense_results: list[RetrievedChunk] = []
        lexical_results: list[RetrievedChunk] = []

        if strategy in ("dense", "hybrid_rrf", "hybrid_rerank"):
            t0 = time.perf_counter()
            q_vec = await self.embedder.embed_query(query)
            spans.append(
                SpanTiming(
                    name="embed_query",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    metadata={
                        "provider": self.settings.embedding_provider,
                        "dim": self.embedder.dim,
                    },
                )
            )

            t0 = time.perf_counter()
            dense_k = max(self.settings.dense_top_k, k_final)
            if self._is_postgres:
                dense_results = await self._dense_search_postgres(
                    q_vec, dense_k, detected, source_type
                )
            else:
                dense_results = await self._dense_search_memory(
                    q_vec, dense_k, detected, source_type
                )
            spans.append(
                SpanTiming(
                    name="dense_hnsw",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    metadata={
                        "backend": "pgvector_hnsw" if self._is_postgres else "numpy_cosine",
                        "candidates": len(dense_results),
                    },
                )
            )

        if strategy in ("bm25", "hybrid_rrf", "hybrid_rerank"):
            t0 = time.perf_counter()
            lex_k = max(self.settings.lexical_top_k, k_final)
            if self._is_postgres:
                lexical_results = await self._lexical_search_postgres(
                    query, lex_k, detected, source_type
                )
            else:
                lexical_results = await self._lexical_search_memory(
                    query, lex_k, detected, source_type
                )
            spans.append(
                SpanTiming(
                    name="bm25_lexical",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    metadata={
                        "backend": "postgres_gin" if self._is_postgres else "bm25_memory",
                        "candidates": len(lexical_results),
                    },
                )
            )

        if strategy == "bm25":
            return lexical_results[:k_final], detected, spans

        if strategy == "dense":
            return dense_results[:k_final], detected, spans

        t0 = time.perf_counter()
        rrf_k_out = (
            max(self.settings.rrf_top_k, k_final)
            if strategy == "hybrid_rerank"
            else k_final
        )
        fused = self.fuse_rrf(dense_results, lexical_results, top_k=rrf_k_out)
        spans.append(
            SpanTiming(
                name="rrf_fusion",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                metadata={
                    "rrf_k": self.settings.rrf_k,
                    "alpha": self.settings.rrf_alpha,
                    "fused": len(fused),
                },
            )
        )

        if strategy == "hybrid_rrf":
            return fused[:k_final], detected, spans

        t0 = time.perf_counter()
        reranked = await self.reranker.rerank(
            query=query,
            candidates=fused,
            top_k=k_final,
            detected_language=detected,
        )
        top_score = reranked[0].rerank_score if reranked and reranked[0].rerank_score else 0.0
        spans.append(
            SpanTiming(
                name="rerank",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                metadata={
                    "provider": self.settings.reranker_provider,
                    "top_score": round(float(top_score), 4),
                    "returned": len(reranked),
                },
            )
        )
        return reranked, detected, spans

    def check_abstention(
        self,
        chunks: list[RetrievedChunk],
        detected_language: Language,
        tau: float | None = None,
    ) -> tuple[bool, str | None, float]:
        """Evaluate abstention gate on retrieved/reranked chunks.

        Returns (should_abstain, reason, top_score).
        """
        threshold = self.settings.abstention_tau if tau is None else tau
        if not chunks:
            return True, "empty_evidence", 0.0

        top = chunks[0]
        top_score = float(top.rerank_score if top.rerank_score is not None else top.score)
        if top.language != detected_language:
            return True, "language_mismatch", top_score
        if top_score < threshold:
            return True, "below_tau_threshold", top_score
        return False, None, top_score
