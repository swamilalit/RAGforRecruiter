"""Three retrievers over resume chunks: BM25 (keywords), dense (meaning), and a hybrid that
fuses both with Reciprocal Rank Fusion.

Why hybrid: recruiters search with exact terms ("PySpark", "CFA") that BM25 nails, and with
paraphrases ("container orchestration" for Kubernetes) that only embeddings catch.
eval/run_eval.py measures each one on a labeled query set.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk

TOKEN_RE = re.compile(r"[a-z0-9+#.]+")
STOPWORDS = frozenset(
    (
        "a an and are as at be by for from has have in is it of on or that the to was were"
        " who which with what candidates candidate does do any our"
    ).split()
)


def tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Embedder(Protocol):
    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """bge-small-en-v1.5 by default: 33M parameters, runs on a laptop CPU."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.cache_dir = cache_dir

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if is_query and "bge" in self.model_name:
            texts = [self.QUERY_PREFIX + t for t in texts]
        cache = self._cache_path(texts) if self.cache_dir and not is_query else None
        if cache and cache.exists():
            return np.load(cache)
        vecs = self.model.encode(
            list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vecs)
        return vecs

    def _cache_path(self, texts: Sequence[str]) -> Path:
        h = hashlib.sha256(("\x00".join(texts) + self.model_name).encode()).hexdigest()[:16]
        return self.cache_dir / f"emb-{h}.npy"  # type: ignore[operator]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.encode([c.text for c in chunks])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self.embedder.encode([query], is_query=True)[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    """RRF (Cormack et al., 2009): score = sum over rankers of 1 / (k + rank)."""
    fused: dict[str, float] = defaultdict(float)
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.chunk.chunk_id] += 1.0 / (k + rank)
            by_id[hit.chunk.chunk_id] = hit.chunk
    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [Hit(by_id[cid], score) for cid, score in ordered]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, pool: int = 30):
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, embedder)
        self.pool = pool

    def search(self, query: str, k: int = 10) -> list[Hit]:
        fused = reciprocal_rank_fusion(
            [self.bm25.search(query, self.pool), self.dense.search(query, self.pool)]
        )
        return fused[:k]


def rank_candidates(hits: list[Hit], k: int) -> list[str]:
    """Collapse chunk hits to a ranked list of distinct candidate ids (best chunk wins)."""
    seen: list[str] = []
    for h in hits:
        if h.chunk.candidate_id not in seen:
            seen.append(h.chunk.candidate_id)
        if len(seen) == k:
            break
    return seen


def diversify(hits: list[Hit], k: int, per_candidate: int = 2) -> list[Hit]:
    """Keep at most `per_candidate` chunks per person so one long resume can't fill the context."""
    counts: dict[str, int] = defaultdict(int)
    out: list[Hit] = []
    for h in hits:
        if counts[h.chunk.candidate_id] < per_candidate:
            out.append(h)
            counts[h.chunk.candidate_id] += 1
        if len(out) == k:
            break
    return out
