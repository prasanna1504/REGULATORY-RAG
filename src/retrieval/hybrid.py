"""Reciprocal Rank Fusion: combines sparse + dense rankings.

RRF side-steps the problem of BM25 scores and cosine similarities living
on different scales. The fused score of document d is:

    score(d) = sum over rankers r of 1 / (k + rank_r(d))

where rank_r starts at 1. Cormack et al. found k=60 works well broadly.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.config import DENSE_TOP_K, RRF_K, SPARSE_TOP_K
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import BM25Retriever


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever | None = None,
        sparse: BM25Retriever | None = None,
        k_rrf: int = RRF_K,
    ):
        self.dense = dense or DenseRetriever()
        self.sparse = sparse or BM25Retriever()
        self.k_rrf = k_rrf

    def retrieve(
        self,
        query: str,
        top_k_dense: int = DENSE_TOP_K,
        top_k_sparse: int = SPARSE_TOP_K,
        final_k: int = DENSE_TOP_K,
    ) -> list[dict[str, Any]]:
        dense_hits = self.dense.retrieve(query, top_k_dense)
        sparse_hits = self.sparse.retrieve(query, top_k_sparse)

        fused_scores: dict[str, float] = defaultdict(float)
        provenance: dict[str, set[str]] = defaultdict(set)
        chunk_lookup: dict[str, dict[str, Any]] = {}

        for ranking_name, hits in (("dense", dense_hits), ("sparse", sparse_hits)):
            for rank, hit in enumerate(hits, start=1):
                cid = hit["chunk_id"]
                fused_scores[cid] += 1.0 / (self.k_rrf + rank)
                provenance[cid].add(ranking_name)
                # First seen hit wins the lookup; content is identical anyway.
                chunk_lookup.setdefault(cid, hit)

        ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:final_k]
        out = []
        for cid in ranked_ids:
            hit = dict(chunk_lookup[cid])
            hit["score"] = fused_scores[cid]
            hit["retriever"] = "hybrid"
            hit["sources"] = sorted(provenance[cid])
            out.append(hit)
        return out
