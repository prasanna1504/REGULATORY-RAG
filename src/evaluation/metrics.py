"""Rule-based retrieval metrics over a gold-labelled eval set.

A gold question record looks like:
    {
      "question_id": "Q001",
      "question": "...",
      "gold_chunk_ids": ["doc_0001", "doc_0003"],
      "gold_doc_ids":   ["doc"],            # optional, used as fallback match
      "type": "simple" | "multi_hop"
    }

Matching is done on chunk_id by default; when gold_doc_ids is present we
additionally credit a retrieved chunk whose doc_id matches.
"""
from __future__ import annotations

import math
from typing import Any, Sequence


def _is_match(retrieved: dict[str, Any], gold_chunks: set[str], gold_docs: set[str]) -> bool:
    if retrieved["chunk_id"] in gold_chunks:
        return True
    meta_doc = (retrieved.get("metadata") or {}).get("doc_id")
    if meta_doc and meta_doc in gold_docs:
        return True
    # The chunk_id encodes doc_id as "<doc_id>_NNNN", accept prefix hits too.
    base = retrieved["chunk_id"].rsplit("_", 1)[0]
    return base in gold_docs


def recall_at_k(retrieved: Sequence[dict], gold: dict, k: int) -> float:
    gold_chunks = set(gold.get("gold_chunk_ids", []))
    gold_docs = set(gold.get("gold_doc_ids", []))
    if not gold_chunks and not gold_docs:
        return float("nan")
    hits = [r for r in retrieved[:k] if _is_match(r, gold_chunks, gold_docs)]
    # Recall is measured against the chunk set when we have one, else doc set.
    target = gold_chunks if gold_chunks else gold_docs
    hit_ids = {r["chunk_id"] if r["chunk_id"] in target else r.get("metadata", {}).get("doc_id") for r in hits}
    hit_ids &= target
    return len(hit_ids) / len(target)


def mrr(retrieved: Sequence[dict], gold: dict) -> float:
    gold_chunks = set(gold.get("gold_chunk_ids", []))
    gold_docs = set(gold.get("gold_doc_ids", []))
    for i, r in enumerate(retrieved, start=1):
        if _is_match(r, gold_chunks, gold_docs):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[dict], gold: dict, k: int) -> float:
    gold_chunks = set(gold.get("gold_chunk_ids", []))
    gold_docs = set(gold.get("gold_doc_ids", []))
    gains = [
        1.0 if _is_match(r, gold_chunks, gold_docs) else 0.0
        for r in retrieved[:k]
    ]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_count = min(k, len(gold_chunks) or len(gold_docs) or 1)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))
    return (dcg / idcg) if idcg > 0 else 0.0


def aggregate(records: list[dict[str, float]]) -> dict[str, float]:
    """Mean across records, skipping NaN. Adds <metric>_nan_count for any metric
    that has at least one NaN value across records."""
    if not records:
        return {}
    keys = {k for r in records for k in r}
    out: dict[str, float] = {}
    for k in keys:
        all_vals = [r[k] for r in records if k in r]
        nan_count = sum(1 for v in all_vals if isinstance(v, float) and math.isnan(v))
        vals = [v for v in all_vals if not (isinstance(v, float) and math.isnan(v))]
        out[k] = sum(vals) / len(vals) if vals else float("nan")
        if nan_count > 0:
            out[f"{k}_nan_count"] = nan_count
    return out
