"""Build dense + sparse retrieval indices from raw PDFs.

Usage:
    python scripts/build_index.py               # parse + chunk + index
    python scripts/build_index.py --skip-parse  # reuse existing processed JSONs
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Allow running from repo root without installing as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import INDEX_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402
from src.ingestion.chunker import Chunk, chunk_document  # noqa: E402
from src.ingestion.indexer import Indexer  # noqa: E402
from src.ingestion.pdf_parser import parse_all_pdfs  # noqa: E402


def load_processed(processed_dir: Path) -> list[dict]:
    docs = []
    for path in sorted(processed_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        with open(path) as f:
            docs.append(json.load(f))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--skip-parse", action="store_true")
    parser.add_argument("--skip-dense", action="store_true", help="Only rebuild BM25 (fast iteration)")
    args = parser.parse_args()

    if not args.skip_parse:
        print(f"[1/3] Parsing PDFs from {args.raw_dir}")
        written = parse_all_pdfs(args.raw_dir, args.processed_dir)
        print(f"      wrote {len(written)} processed JSON files")
    else:
        print("[1/3] Skipping parse (re-using existing processed JSON)")

    print(f"[2/3] Loading + chunking processed docs from {args.processed_dir}")
    docs = load_processed(args.processed_dir)
    if not docs:
        raise SystemExit(f"No processed docs found in {args.processed_dir}. Did you drop PDFs into {args.raw_dir}/?")

    # Persist chunks as JSONL incrementally (avoids large in-memory list for the file dump).
    chunks_path = args.processed_dir / "_all_chunks.jsonl"
    all_chunks: list[Chunk] = []
    with open(chunks_path, "w") as chunks_fh:
        for doc in docs:
            for chunk in chunk_document(doc):
                chunks_fh.write(json.dumps(asdict(chunk)) + "\n")
                all_chunks.append(chunk)
    print(f"      produced {len(all_chunks)} chunks across {len(docs)} docs")

    print(f"[3/3] Indexing into {args.index_dir}")
    indexer = Indexer(args.index_dir)
    indexer.build_sparse_index(all_chunks)
    if not args.skip_dense:
        indexer.build_dense_index(all_chunks)
    print("Done.")


if __name__ == "__main__":
    main()
