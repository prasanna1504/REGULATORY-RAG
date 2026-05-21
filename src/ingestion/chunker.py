"""Token-aware chunking that respects regulatory structure.

Strategy: split on section markers first (e.g. "1.", "(a)", "Section 3.2"),
pack sections into ~512 token chunks, and fall back to a sliding token
window for sections that individually exceed the budget. Overlap of 50
tokens keeps context at chunk boundaries.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import tiktoken

from src.config import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS

_ENC = tiktoken.get_encoding("cl100k_base")

# Common section starters in Indian regulatory PDFs.
_SECTION_RE = re.compile(
    r"(?=\n\s*(?:\d+\.\s|\(\w\)\s|Section\s+\d+|Chapter\s+[IVX]+|Part\s+[IVX]+|Annex(?:ure)?\s+\w))",
    re.IGNORECASE,
)

# Minimum fraction of Latin characters required for a chunk to be kept.
# Filters out Hindi/Devanagari bilingual pages and OCR garbage from IRDAI/SEBI PDFs.
_MIN_LATIN_RATIO = 0.30


def _is_valid_chunk(text: str) -> bool:
    """Return False for Hindi, Devanagari, or heavily garbled OCR chunks."""
    if not text:
        return False
    latin = len(re.findall(r"[a-zA-Z]", text))
    return latin / len(text) >= _MIN_LATIN_RATIO


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    page_num: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _split_on_structure(text: str) -> list[str]:
    parts = _SECTION_RE.split(text)
    # Collapse empty fragments / whitespace-only pieces.
    return [p.strip() for p in parts if p and p.strip()]


def _sliding_window(text: str, size: int, overlap: int) -> list[str]:
    tokens = _ENC.encode(text)
    out = []
    step = max(1, size - overlap)
    for i in range(0, len(tokens), step):
        window = tokens[i : i + size]
        out.append(_ENC.decode(window))
        if i + size >= len(tokens):
            break
    return out


def chunk_document(
    doc: dict[str, Any],
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    idx = 0
    doc_id = doc["doc_id"]
    base_meta = {
        "regulator": doc.get("regulator", ""),
        "title": doc.get("title", ""),
        **(doc.get("metadata") or {}),
    }

    def emit(text: str, page_num: int) -> None:
        nonlocal idx
        text = text.strip()
        if not text or not _is_valid_chunk(text):
            return
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_{idx:04d}",
                doc_id=doc_id,
                text=text,
                page_num=page_num,
                token_count=count_tokens(text),
                metadata=base_meta,
            )
        )
        idx += 1

    for page in doc["pages"]:
        page_text = page.get("text", "") or ""
        page_num = page.get("page_num", 0)
        if not page_text.strip():
            continue

        sections = _split_on_structure(page_text) or [page_text]
        buffer = ""
        buffer_tokens = 0
        for section in sections:
            section_tokens = count_tokens(section)
            if section_tokens > chunk_size:
                if buffer:
                    emit(buffer, page_num)
                    buffer = ""
                    buffer_tokens = 0
                for window in _sliding_window(section, chunk_size, overlap):
                    emit(window, page_num)
                continue

            if buffer_tokens + section_tokens + 2 <= chunk_size:
                buffer = f"{buffer}\n\n{section}".strip() if buffer else section
                buffer_tokens += section_tokens + 2
            else:
                emit(buffer, page_num)
                buffer = section
                buffer_tokens = section_tokens

        if buffer:
            emit(buffer, page_num)

    return chunks


def chunks_to_dicts(chunks: list[Chunk]) -> list[dict[str, Any]]:
    return [asdict(c) for c in chunks]
