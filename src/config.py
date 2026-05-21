"""Central configuration for RegulatoryRAG.

Single source of truth for paths, model names, and retrieval thresholds so
other modules never hard-code them.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"           # PDFs organized as raw/{RBI,SEBI,IRDAI}/*.pdf
PROCESSED_DIR = DATA_DIR / "processed"  # Parsed + chunked JSON
INDEX_DIR = DATA_DIR / "indices"      # Chroma + BM25 persistent stores
EVAL_DIR = DATA_DIR / "eval"          # Gold questions + internals output
RESULTS_DIR = ROOT / "results"

REGULATORS = ("RBI", "SEBI", "IRDAI")

# --- Models ---
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL = "BAAI/bge-reranker-large"

# --- Retrieval ---
CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 50
RRF_K = 60            # Reciprocal Rank Fusion smoothing constant (paper default)
DENSE_TOP_K = 30
SPARSE_TOP_K = 30
RERANK_TOP_K = 7      # Optimized for Groq TPM limits (Limit 12k)

COLLECTION_NAME = "regulations"

# --- Generation ---
DEFAULT_GEN_MODEL = "groq:llama-3.3-70b-versatile"    # Groq free tier
SUPPORTED_MODELS = (
    "groq:llama-3.3-70b-versatile",
    "groq:llama-3.1-8b-instant",
    "google:gemini-1.5-flash",
    "google:gemini-2.0-flash",
    "openai:gpt-4o-mini",
)
JUDGE_MODEL = "groq:llama-3.1-8b-instant"

# Refusal is expected behavior when context is insufficient -- track it as a metric.
REFUSAL_MARKER = "The provided regulations do not contain sufficient information"
