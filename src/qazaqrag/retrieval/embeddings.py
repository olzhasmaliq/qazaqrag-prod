"""Embedding provider interfaces: deterministic multilingual mock, OpenAI-compat, and BGE-M3 API."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np
from openai import AsyncOpenAI

from qazaqrag.config import Settings

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁәғқңөұүһіӘҒҚҢӨҰҮҺІ0-9]+")


def _l2_normalize(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    return (vec / norm).astype(np.float32).tolist()


class Embedder(ABC):
    """Abstract async embedding provider."""

    dim: int

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into L2-normalized vectors of dimension `self.dim`."""

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return (await self.embed_texts([query]))[0]


class MockHashEmbedder(Embedder):
    """Deterministic, low-RAM multilingual char-ngram + stem signed-hash embedder.

    Captures Kazakh/Russian agglutinative and inflectional morphology via character 3-5-grams
    and word prefix stems without requiring any GPU or multi-GB model weights.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return idx, sign

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
        if not tokens:
            return [0.0] * self.dim

        for tok in tokens:
            # Skip single-char noise except digits
            if len(tok) < 2 and not tok.isdigit():
                continue

            # Exact token feature (moderate weight)
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 1.1

            # Prefix stems capture Kazakh/Russian morphological suffixes
            if len(tok) >= 4:
                for p_len in (4, 5, 6):
                    if len(tok) >= p_len:
                        idx, sign = self._hash_feature(f"p{p_len}:{tok[:p_len]}")
                        vec[idx] += sign * 0.85

            # Character 3-grams and 4-grams capture subword roots across inflections
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) >= n:
                    weight = 0.45 / math.sqrt(len(padded) - n + 1)
                    for i in range(len(padded) - n + 1):
                        gram = padded[i : i + n]
                        idx, sign = self._hash_feature(f"c{n}:{gram}")
                        vec[idx] += sign * weight

        return _l2_normalize(vec)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OpenAIEmbedder(Embedder):
    """OpenAI-compatible embedding provider (OpenAI, Gemini OpenAI-compat, vLLM, Ollama)."""

    def __init__(
        self,
        model: str,
        dim: int,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.dim = dim
        self._client = AsyncOpenAI(api_key=api_key or "not-set", base_url=base_url)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        kwargs: dict[str, object] = {"model": self.model, "input": texts}
        if "text-embedding-3" in self.model:
            kwargs["dimensions"] = self.dim
        response = await self._client.embeddings.create(**kwargs)  # type: ignore[arg-type]
        vectors: list[list[float]] = []
        for item in response.data:
            arr = np.asarray(item.embedding[: self.dim], dtype=np.float64)
            if len(arr) < self.dim:
                padded = np.zeros(self.dim, dtype=np.float64)
                padded[: len(arr)] = arr
                arr = padded
            vectors.append(_l2_normalize(arr))
        return vectors


class BGEM3APIEmbedder(Embedder):
    """Remote BAAI/bge-m3 embedding endpoint (Colab T4 FastAPI / HuggingFace TEI)."""

    def __init__(
        self,
        base_url: str,
        dim: int = 1024,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.dim = dim
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(
                f"{self.base_url}/embed",
                json={"inputs": texts, "normalize": True},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        raw_vecs = data["embeddings"] if isinstance(data, dict) else data
        return [_l2_normalize(np.asarray(v[: self.dim], dtype=np.float64)) for v in raw_vecs]


def build_embedder(settings: Settings) -> Embedder:
    """Instantiate configured embedding provider."""
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
        )
    if settings.embedding_provider == "bge_m3":
        if not settings.embedding_base_url:
            raise ValueError("QAZAQRAG_EMBEDDING_BASE_URL is required for bge_m3 provider")
        return BGEM3APIEmbedder(
            base_url=settings.embedding_base_url,
            dim=settings.embedding_dim,
            api_key=settings.embedding_api_key,
        )
    return MockHashEmbedder(dim=settings.embedding_dim)
