"""Emit data/eval/gold_questions.json from the HuggingFace dataset's eval split.

The ``gold_chunk_ids`` in each record are the deterministic ids used by
``build_index_from_hf.py``, so the eval harness gets exact Recall@k without
any fuzzy matching.

Usage:
    python scripts/build_gold_from_hf.py                       # full 1000 eval rows
    python scripts/build_gold_from_hf.py --limit 100           # quick iteration
    python scripts/build_gold_from_hf.py --include-rephrased   # 2x rows (original + rephrased)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EVAL_DIR  # noqa: E402
from src.ingestion.hf_dataset_loader import (  # noqa: E402
    DEFAULT_DATASET_NAME,
    load_gold_questions,
    write_gold_questions,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--split", default="eval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-rephrased", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=EVAL_DIR / "gold_questions.json"
    )
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    records = load_gold_questions(
        dataset_name=args.dataset,
        split=args.split,
        limit=args.limit,
        include_rephrased=args.include_rephrased,
        cache_dir=args.cache_dir,
    )
    write_gold_questions(records, args.out)
    print(f"Wrote {len(records)} gold questions to {args.out}")
    print(
        "Remember to build the index from the same dataset so chunk ids match:\n"
        "  python scripts/build_index_from_hf.py"
    )


if __name__ == "__main__":
    main()
