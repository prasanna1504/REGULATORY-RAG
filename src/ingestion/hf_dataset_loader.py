"""Load the Vishva007/RBI-Circular-QA-Dataset (HuggingFace) as both a
retrieval corpus and an aligned gold eval set.

Dataset card: https://huggingface.co/datasets/Vishva007/RBI-Circular-QA-Dataset
License: MIT.

Schema snapshot (as of 2026-04):
  - document, filename, regulation_area, applicable_to, issued_on, key_topics
  - chunks_text        (the actual source passage -- what we index)
  - is_table
  - question, answer, evaluation_criteria, category, estimated_difficulty
  - rephrased_question, rephrased_answer   (eval split only)
  - data_source        ("original" | "rephrased")

The dataset has ~3x augmentation per unique chunk (one original + two
rephrased variants share the same chunks_text). We de-duplicate by
content so a chunk is indexed once regardless of how many Q&A rows
reference it.

Chunk IDs are deterministic: ``{filename_stem}_{sha1(chunks_text)[:10]}``.
That lets us emit gold questions with ``gold_chunk_ids`` that match the
index without needing a side lookup table.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

from src.ingestion.chunker import Chunk, count_tokens

DEFAULT_DATASET_NAME = "Vishva007/RBI-Circular-QA-Dataset"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FILENAME_STEM_RE = re.compile(r"\.pdf$", re.IGNORECASE)


def _filename_stem(filename: str) -> str:
    stem = _FILENAME_STEM_RE.sub("", filename or "").strip()
    # Keep chunk ids filesystem-friendly: replace whitespace / path separators.
    return re.sub(r"[\s/\\]+", "_", stem) or "UNKNOWN_DOC"


def _chunk_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def chunk_id_for(filename: str, chunks_text: str) -> str:
    """Deterministic chunk id used by both the corpus loader and the gold loader."""
    return f"{_filename_stem(filename)}_{_chunk_hash(chunks_text)}"


def _row_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "regulator": "RBI",
        "title": row.get("document") or _filename_stem(row.get("filename", "")),
        "filename": row.get("filename", ""),
        "regulation_area": row.get("regulation_area", ""),
        "applicable_to": row.get("applicable_to", ""),
        "issued_on": row.get("issued_on", ""),
        "key_topics": row.get("key_topics", []) or [],
        "is_table": bool(row.get("is_table", False)),
        "source": "hf:Vishva007/RBI-Circular-QA-Dataset",
    }


# ---------------------------------------------------------------------------
# Corpus loader
# ---------------------------------------------------------------------------

def iter_corpus_chunks(
    dataset_name: str = DEFAULT_DATASET_NAME,
    split: str | Iterable[str] = ("train", "eval"),
    limit: int | None = None,
    cache_dir: str | None = None,
) -> Iterator[Chunk]:
    """Yield unique :class:`Chunk` instances from the dataset.

    Parameters
    ----------
    split:
        A single split name or iterable of split names. Defaults to both
        train and eval so the corpus is as complete as possible.
    limit:
        Optional ceiling on unique chunks emitted (not rows scanned). Use
        this for fast smoke-tests; ``None`` emits all unique chunks.
    """
    from datasets import load_dataset  # noqa: WPS433

    splits = (split,) if isinstance(split, str) else tuple(split)
    seen: set[str] = set()

    for split_name in splits:
        ds = load_dataset(dataset_name, split=split_name, cache_dir=cache_dir)
        for batch in ds.iter(batch_size=512):
            n = len(next(iter(batch.values())))
            for i in range(n):
                row = {k: v[i] for k, v in batch.items()}
                text = row.get("chunks_text") or ""
                if not text.strip():
                    continue
                cid = chunk_id_for(row.get("filename", ""), text)
                if cid in seen:
                    continue
                seen.add(cid)

                yield Chunk(
                    chunk_id=cid,
                    doc_id=_filename_stem(row.get("filename", "")),
                    text=text,
                    page_num=0,                 # dataset does not carry page numbers
                    token_count=count_tokens(text),
                    metadata=_row_metadata(row),
                )
                if limit is not None and len(seen) >= limit:
                    return


def load_corpus_chunks(
    dataset_name: str = DEFAULT_DATASET_NAME,
    split: str | Iterable[str] = ("train", "eval"),
    limit: int | None = None,
    cache_dir: str | None = None,
) -> list[Chunk]:
    return list(iter_corpus_chunks(dataset_name, split=split, limit=limit, cache_dir=cache_dir))


# ---------------------------------------------------------------------------
# Gold set loader
# ---------------------------------------------------------------------------

def load_gold_questions(
    dataset_name: str = DEFAULT_DATASET_NAME,
    split: str = "eval",
    limit: int | None = None,
    include_rephrased: bool = False,
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Emit gold questions in the schema used by ``src/evaluation/runner.py``.

    Each record looks like::

        {
          "question_id": "HFEVAL_0001",
          "question": "...",
          "expected_answer": "...",
          "gold_chunk_ids": ["<deterministic chunk id>"],
          "gold_doc_ids":   ["<filename stem>"],
          "type": "simple",
          "difficulty": 3,
          "regulation_area": "...",
          "data_source": "original"
        }

    The ``gold_chunk_ids`` are the *same* deterministic ids produced by
    :func:`iter_corpus_chunks`, so Recall@k is a direct set intersection.
    """
    from datasets import load_dataset  # noqa: WPS433

    ds = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
    gold: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        text = row.get("chunks_text") or ""
        if not text.strip():
            continue

        cid = chunk_id_for(row.get("filename", ""), text)
        doc_stem = _filename_stem(row.get("filename", ""))

        gold.append(
            {
                "question_id": f"HFEVAL_{len(gold):04d}",
                "question": row.get("question") or "",
                "expected_answer": row.get("answer") or "",
                "gold_chunk_ids": [cid],
                "gold_doc_ids": [doc_stem],
                "type": "simple",
                "difficulty": int(row.get("estimated_difficulty") or 0),
                "regulation_area": row.get("regulation_area", ""),
                "data_source": row.get("data_source", "original"),
                "evaluation_criteria": row.get("evaluation_criteria", ""),
            }
        )
        if include_rephrased and row.get("rephrased_question"):
            gold.append(
                {
                    "question_id": f"HFEVAL_{len(gold):04d}",
                    "question": row.get("rephrased_question") or "",
                    "expected_answer": row.get("rephrased_answer") or row.get("answer") or "",
                    "gold_chunk_ids": [cid],
                    "gold_doc_ids": [doc_stem],
                    "type": "simple",
                    "difficulty": int(row.get("estimated_difficulty") or 0),
                    "regulation_area": row.get("regulation_area", ""),
                    "data_source": "rephrased",
                    "evaluation_criteria": row.get("evaluation_criteria", ""),
                }
            )

        if limit is not None and len(gold) >= limit:
            break

    return gold


# ---------------------------------------------------------------------------
# Convenience I/O
# ---------------------------------------------------------------------------

def write_gold_questions(records: list[dict[str, Any]], output_path: Path) -> None:
    import json

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2))
