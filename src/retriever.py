"""Four retrieval strategies for UAS comparison: BM25, Dense, Hybrid, and TBM-Guided."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.config import DEFAULT_TOP_K, RRF_K
from src.ingest import build_index, embed_texts, tokenize
from src.taxonomy import TBMRouter

RetrievalMode = Literal["bm25", "dense", "hybrid", "tbm_guided"]


@dataclass
class RetrievalResult:
    """Retrieved chunks plus routing diagnostics and latency."""

    chunks: list[dict[str, Any]]
    mode: RetrievalMode
    predicted_towers: list[str]
    latency_ms: float


class ProductRetriever:
    """Unified retriever supporting BM25, Dense FAISS, Hybrid RRF, and TBM-Guided Hybrid."""

    def __init__(self, tower_boost: float = 1.45) -> None:
        self.faiss_index, self.bm25, self.metadata = build_index()
        self.router = TBMRouter(embed_fn=lambda texts: embed_texts(texts, is_query=True))
        self.tower_boost = tower_boost  # multiplicative RRF boost for predicted towers

    def _allowed_indices(self, tower_filter: str | list[str] | None) -> set[int] | None:
        if not tower_filter or tower_filter == "All":
            return None
        towers = {tower_filter} if isinstance(tower_filter, str) else set(tower_filter)
        return {
            i for i, m in enumerate(self.metadata) if m.get("tbm_tower") in towers
        }

    def _bm25_rank(self, query: str, candidate_k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top_idx = np.argsort(scores)[::-1][:candidate_k]
        return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]

    def _dense_rank(self, query: str, candidate_k: int) -> list[tuple[int, float]]:
        q_emb = embed_texts([query], is_query=True)
        scores, indices = self.faiss_index.search(q_emb, candidate_k)
        return [
            (int(idx), float(sc))
            for idx, sc in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "tbm_guided",
        top_k: int = DEFAULT_TOP_K,
        tower_filter: str | list[str] | None = None,
    ) -> RetrievalResult:
        """Retrieve top-k chunks using the selected retrieval mode."""
        t0 = time.perf_counter()
        allowed = self._allowed_indices(tower_filter)
        pool_k = max(top_k * 8, 50) if allowed is None else len(self.metadata)

        predicted_towers: list[str] = []
        scored_indices: list[tuple[int, float]] = []

        if mode == "bm25":
            ranked = self._bm25_rank(query, pool_k)
            scored_indices = [(i, s) for i, s in ranked if allowed is None or i in allowed]

        elif mode == "dense":
            ranked = self._dense_rank(query, pool_k)
            scored_indices = [(i, s) for i, s in ranked if allowed is None or i in allowed]

        elif mode in ("hybrid", "tbm_guided"):
            bm25_list = self._bm25_rank(query, pool_k)
            dense_list = self._dense_rank(query, pool_k)

            rrf_scores: dict[int, float] = {}
            for rank, (idx, _) in enumerate(bm25_list, start=1):
                if allowed is None or idx in allowed:
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
            for rank, (idx, _) in enumerate(dense_list, start=1):
                if allowed is None or idx in allowed:
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

            if mode == "tbm_guided" and allowed is None:
                route_res = self.router.route(query)
                predicted_towers = route_res.predicted_towers
                if predicted_towers:
                    tower_set = set(predicted_towers)
                    # Boost chunks belonging to predicted TBM Tower(s)
                    for idx in list(rrf_scores.keys()):
                        if self.metadata[idx].get("tbm_tower") in tower_set:
                            rrf_scores[idx] *= self.tower_boost

            scored_indices = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        top_items = scored_indices[:top_k]
        chunks: list[dict[str, Any]] = []
        for idx, score in top_items:
            item = dict(self.metadata[idx])
            item["retrieval_score"] = round(float(score), 5)
            chunks.append(item)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RetrievalResult(
            chunks=chunks,
            mode=mode,
            predicted_towers=predicted_towers,
            latency_ms=latency_ms,
        )
