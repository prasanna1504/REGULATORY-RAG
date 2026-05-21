"""Build retrieval indices directly from the RBI-Circular-QA HuggingFace dataset.

This is an alternative to ``scripts/build_index.py`` for users who want to
skip manual PDF curation and work entirely from the Vishva007 dataset.

Usage:
    python scripts/build_index_from_hf.py                  # index everything
    python scripts/build_index_from_hf.py --limit 2000     # fast smoke test
    python scripts/build_index_from_hf.py --split eval     # eval split only

Produces the same dense (Chroma) + sparse (BM25) indices that
``HybridRetriever`` / ``MetaRetriever`` expect downstream.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import INDEX_DIR, PROCESSED_DIR  # noqa: E402
from src.ingestion.hf_dataset_loader import DEFAULT_DATASET_NAME, load_corpus_chunks  # noqa: E402
from src.ingestion.indexer import Indexer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME)
    parser.add_argument(
        "--split",
        default="both",
        help="train, eval, or both (default)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap on unique chunks indexed")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--skip-dense", action="store_true", help="BM25 only (fast iteration)")
    parser.add_argument("--cache-dir", default=None, help="HF datasets cache directory")
    args = parser.parse_args()

    splits = ("train", "eval") if args.split == "both" else (args.split,)

    print(f"[1/2] Loading chunks from {args.dataset} (splits={splits}, limit={args.limit})")
    chunks = load_corpus_chunks(
        dataset_name=args.dataset,
        split=splits,
        limit=args.limit,
        cache_dir=args.cache_dir,
    )
    if not chunks:
        raise SystemExit("No chunks loaded -- is the dataset name correct?")
    print(f"      loaded {len(chunks)} unique chunks")

    # Persist the materialised chunk list for debugging / inspection.
    dump_path = PROCESSED_DIR / "_hf_chunks.json"
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    dump_path.write_text(json.dumps([asdict(c) for c in chunks], indent=2))
    print(f"      wrote chunk dump to {dump_path}")

    print(f"[2/2] Indexing into {args.index_dir}")
    indexer = Indexer(args.index_dir)
    indexer.build_sparse_index(chunks)
    if not args.skip_dense:
        indexer.build_dense_index(chunks)
    print("Done.")


if __name__ == "__main__":
    main()
