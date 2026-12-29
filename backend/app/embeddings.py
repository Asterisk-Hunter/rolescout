"""Embedding providers: Gemini (``google-genai``) with deterministic offline 768-dim fallback.

When ``GEMINI_API_KEY`` is configured and ``google-genai`` is installed, embeddings come
directly from Gemini (e.g. ``gemini-embedding-001`` with ``output_dimensionality=768``).
Otherwise we produce stable, L2-normalized 768-dim vectors combining word + char n-gram
feature hashing + light semantic synonym expansion so hybrid retrieval, ranking, and
evals run deterministically with zero API cost.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9\+\#\.]{2,}")

# Lightweight synonym clusters used *only* by the offline fallback embedder so semantic
# paraphrases (e.g. "assistant" <-> "agent", "vector" <-> "semantic") still project close
# together even before a Gemini API key is configured.
_SEMANTIC_GROUPS: tuple[tuple[str, ...], ...] = (
    ("agent", "agents", "copilot", "assistant", "workflow", "automation", "autonomous"),
    ("tool", "tools", "calling", "function", "api", "mcp", "schema", "structured"),
    ("llm", "language", "prompt", "prompting", "genai", "transformer", "transformers"),
    ("rag", "retrieval", "grounded", "citation", "citations", "faithfulness", "knowledge"),
    ("semantic", "vector", "embedding", "embeddings", "dense", "pgvector", "hnsw", "similarity"),
    ("search", "ranking", "rerank", "reranking", "rrf", "bm25", "discovery", "matching"),
    ("recommender", "recommendation", "personalization", "personalisation", "feed"),
    ("eval", "evals", "evaluation", "benchmark", "golden", "recall", "mrr", "ndcg", "hallucination"),
    ("job", "jobs", "career", "hiring", "recruiting", "resume", "candidate", "internship", "intern"),
    ("postgres", "postgresql", "sql", "database", "indexing", "partitioning", "alembic"),
    ("queue", "queues", "worker", "workers", "webhook", "webhooks", "async", "distributed", "latency", "p99"),
    ("docker", "container", "containers", "cloud", "gcp", "nginx", "deploy", "ci", "devops", "sandbox"),
    ("nextjs", "react", "typescript", "frontend", "tailwind", "dashboard"),
    ("fastapi", "backend", "python", "rest", "websocket", "websockets"),
    ("gurugram", "gurgaon", "delhi", "ncr", "noida"),
    ("bengaluru", "bangalore"),
    ("memory", "context", "session", "preferences", "remember"),
    ("ingest", "ingestion", "incremental", "dedup", "deduplication", "hash", "sync", "tombstone", "etl"),
)

_TOKEN_TO_GROUP: dict[str, int] = {}
for _gid, _words in enumerate(_SEMANTIC_GROUPS):
    for _w in _words:
        _TOKEN_TO_GROUP[_w] = _gid


class EmbeddingProvider(Protocol):
    model_name: str
    dim: int

    def embed_texts(self, texts: Sequence[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]: ...


class LocalHashEmbedder:
    """Deterministic 768-dim L2-normalized dense embedder (zero external calls)."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.model_name = f"local-hash-semantic-{dim}"

    def _hash_bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return idx, sign

    def embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = (text or "").lower()
        tokens = TOKEN_RE.findall(lowered)
        for tok in tokens:
            idx, sign = self._hash_bucket(f"w:{tok}")
            vec[idx] += sign * 1.0
            gid = _TOKEN_TO_GROUP.get(tok)
            if gid is not None:
                gidx, gsign = self._hash_bucket(f"g:{gid}")
                vec[gidx] += gsign * 2.1
        # Add character 3-4 grams for fuzzy morphological matching (e.g. rank/ranking).
        for tok in tokens[:180]:
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        idx, sign = self._hash_bucket(f"c{n}:{padded[i:i+n]}")
                        vec[idx] += sign * 0.25
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec.tolist()

    def embed_texts(self, texts: Sequence[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        del task_type
        return [self.embed_one(t) for t in texts]


class GeminiEmbedder:
    """Real Gemini embeddings via ``google-genai`` SDK with query cache and 429 backoff."""

    def __init__(self, *, api_key: str, model: str = "gemini-embedding-001", dim: int = 768) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model_name = model
        self.dim = dim
        self._cache: dict[tuple[str, str], list[float]] = {}

    def embed_texts(self, texts: Sequence[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        if not texts:
            return []
        import time
        from google.genai import types

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        results: list[list[float] | None] = [None] * len(texts)
        for i, t in enumerate(texts):
            key = (task_type, t)
            cached = self._cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                missing_indices.append(i)
                missing_texts.append(t)

        batch_size = 32
        for start in range(0, len(missing_texts), batch_size):
            batch = missing_texts[start : start + batch_size]
            batch_indices = missing_indices[start : start + batch_size]
            response = None
            for attempt in range(4):
                try:
                    response = self._client.models.embed_content(
                        model=self.model_name,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            task_type=task_type,
                            output_dimensionality=self.dim,
                        ),
                    )
                    break
                except Exception as exc:
                    if "429" in str(exc) and attempt < 3:
                        time.sleep(12 * (attempt + 1))
                        continue
                    raise
            assert response is not None
            for idx, txt, emb in zip(batch_indices, batch, response.embeddings):
                arr = np.asarray(emb.values, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 1e-12:
                    arr /= norm
                vec = arr.tolist()
                if len(self._cache) < 2048:
                    self._cache[(task_type, txt)] = vec
                results[idx] = vec

        return [r if r is not None else [0.0] * self.dim for r in results]


def build_embedder(*, api_key: str, model: str, dim: int = 768) -> EmbeddingProvider:
    if api_key.strip():
        try:
            import google.genai  # noqa: F401

            return GeminiEmbedder(api_key=api_key.strip(), model=model, dim=dim)
        except Exception:
            pass
    return LocalHashEmbedder(dim=dim)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if a is None or b is None or len(a) == 0 or len(b) == 0 or len(a) != len(b):
        return 0.0
    dot = float(np.dot(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))
    if not math.isfinite(dot):
        return 0.0
    return max(-1.0, min(1.0, dot))
