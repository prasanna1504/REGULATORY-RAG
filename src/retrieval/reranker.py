"""Cross-encoder reranker.

A bi-encoder (used for dense retrieval) only sees the query and passage
separately. A cross-encoder attends over them jointly, so ranks are much
more accurate -- at the cost of being O(N) per candidate instead of O(1).

Reserve it for narrowing the top ~20 candidates from hybrid retrieval
down to the final 5 passed to the generator.
"""
from __future__ import annotations

from typing import Any

from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL


class Reranker:
    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model_name = model_name
        # Eagerly load model to avoid thread-safety issues in multi-hop path
        self._model = CrossEncoder(self.model_name, device="cpu")

    @property
    def model(self) -> CrossEncoder:
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)

        ranked = [
            {**cand, "rerank_score": float(score), "retriever": "reranked"}
            for cand, score in zip(candidates, scores)
        ]
        ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]
