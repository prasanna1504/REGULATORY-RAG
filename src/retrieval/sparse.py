"""BM25 sparse retrieval over the pickled index written by Indexer."""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

from src.config import INDEX_DIR


class BM25Retriever:
    def __init__(self, index_path: Path = INDEX_DIR / "bm25.pkl"):
        with open(index_path, "rb") as fh:
            data = pickle.load(fh)
        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]

    def retrieve(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        scores = self.bm25.get_scores(tokens)
        top_idx = scores.argsort()[::-1][:k]

        out: list[dict[str, Any]] = []
        for i in top_idx:
            if scores[i] <= 0:
                continue
            c = self.chunks[i]
            out.append(
                {
                    "chunk_id": c["chunk_id"],
                    "text": c["text"],
                    "metadata": c["metadata"],
                    "score": float(scores[i]),
                    "retriever": "sparse",
                }
            )
        return out
