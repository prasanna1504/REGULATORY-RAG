"""Master script to build a unified index for RBI, SEBI, and IRDAI.

Aggregates local parsed PDFs and HuggingFace datasets into a single persistent
Chroma (dense) and BM25 (sparse) retrieveable store.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import INDEX_DIR, PROCESSED_DIR
from src.ingestion.chunker import Chunk, chunk_document
from src.ingestion.hf_dataset_loader import load_corpus_chunks
from src.ingestion.indexer import Indexer


def load_local_chunks(processed_dir: Path) -> list[Chunk]:
    """Load and re-chunk all previously parsed SEBI/IRDAI PDFs."""
    all_chunks: list[Chunk] = []
    json_files = sorted(list(processed_dir.glob("*.json")))
    
    # Filter out hidden/cached files starts with underscore
    json_files = [f for f in json_files if not f.name.startswith("_")]
    
    if not json_files:
        print(f"  [WARN] No processed JSON files found in {processed_dir}")
        return []

    for path in json_files:
        with open(path) as f:
            try:
                doc = json.load(f)
                all_chunks.extend(chunk_document(doc))
            except Exception as e:
                print(f"  [ERROR] Failed to load {path.name}: {e}")
                
    return all_chunks


def main() -> None:
    print("\n=== Unified Regulatory Indexer ===")
    
    # 1. Load Local (SEBI/IRDAI)
    print(f"[1/3] Loading local SEBI/IRDAI chunks from {PROCESSED_DIR}...")
    local_chunks = load_local_chunks(PROCESSED_DIR)
    print(f"      -> {len(local_chunks)} chunks loaded")

    # 2. Load RBI (HuggingFace)
    print("[2/3] Loading RBI chunks from HuggingFace (Vishva007/RBI-Circular-QA-Dataset)...")
    try:
        rbi_chunks = load_corpus_chunks()
        print(f"      -> {len(rbi_chunks)} chunks loaded")
    except Exception as e:
        print(f"  [ERROR] Failed to load HF dataset: {e}")
        rbi_chunks = []

    all_chunks = local_chunks + rbi_chunks
    if not all_chunks:
        print("[!] No chunks found to index. Check your data/processed directory and internet connection.")
        return

    print(f"\n+++ Total Corpus Size: {len(all_chunks)} chunks +++")

    # 3. Build Index
    print(f"\n[3/3] Building indices (persisting to {INDEX_DIR})...")
    indexer = Indexer(INDEX_DIR)
    
    # Phase A: Sparse (BM25) - very fast
    print("      -> Initializing BM25 Sparse Index...")
    indexer.build_sparse_index(all_chunks)
    
    # Phase B: Dense (Chroma) - hardware accelerated
    print("      -> Initializing Chroma Dense Index (Hardware Accelerated)...")
    # Using larger batch size fixed in indexer.py
    indexer.build_dense_index(all_chunks)
    
    print("\n--- Unified Index Successfully Completed ---")


if __name__ == "__main__":
    main()
