"""LLM internals study: tokenizer + embedding-collision analysis.

The point is to show *why* Indian financial vocabulary is hard for generic
models -- tokens like "NBFC-ND-SI" or "KYC-CDD" often split awkwardly, and
embeddings can collide on surface-similar but semantically distinct terms.

Outputs a JSON report ready to render in a notebook.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiktoken

from src.config import EMBEDDING_MODEL

# Terms worth inspecting in interviews / benchmark writeups.
DEFAULT_TERMS = [
    "NBFC",
    "NBFC-ND-SI",
    "NBFC-MFI",
    "KYC",
    "KYC-CDD",
    "CRR",
    "SLR",
    "LCR",
    "UPI",
    "PPI",
    "IRDAI",
    "ULIP",
    "FPI",
    "AIF",
    "FLDG",
    "PA-CB",
    "Section 45-IA",
    "PMLA",
    "prepayment penalty",
    "floating rate",
]

TOKENIZERS = {
    "cl100k_base (gpt-4o-mini)": "cl100k_base",
    "o200k_base (gpt-4o)": "o200k_base",
}


def tokenizer_breakdown(terms: list[str] = DEFAULT_TERMS) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for label, enc_name in TOKENIZERS.items():
        try:
            enc = tiktoken.get_encoding(enc_name)
        except Exception as exc:  # noqa: BLE001
            results[label] = {"error": str(exc)}
            continue
        per_term = []
        for term in terms:
            ids = enc.encode(term)
            pieces = [enc.decode([tid]) for tid in ids]
            per_term.append({"term": term, "token_count": len(ids), "pieces": pieces})
        results[label] = per_term
    return results


def embedding_collision(terms: list[str] = DEFAULT_TERMS, model_name: str = EMBEDDING_MODEL) -> dict[str, Any]:
    """For each pair of terms, compute cosine similarity of their embeddings.

    Terms that are semantically very different but embed similarly are
    worth flagging (they drive retrieval confusion).
    """
    from sentence_transformers import SentenceTransformer  # noqa: WPS433
    import numpy as np  # noqa: WPS433

    model = SentenceTransformer(model_name)
    vecs = model.encode(terms, normalize_embeddings=True)
    sims = np.array(vecs) @ np.array(vecs).T

    pairs = []
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            pairs.append({"a": terms[i], "b": terms[j], "cosine": float(sims[i, j])})
    pairs.sort(key=lambda p: p["cosine"], reverse=True)
    return {"model": model_name, "top_similar_pairs": pairs[:20], "bottom_pairs": pairs[-10:]}


def run(output_path: Path, include_embeddings: bool = True) -> dict[str, Any]:
    report = {"tokenizer": tokenizer_breakdown()}
    if include_embeddings:
        report["embedding_collisions"] = embedding_collision()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
    return report
