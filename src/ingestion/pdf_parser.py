"""PDF -> structured markdown + page metadata.

pymupdf4llm preserves tables and section structure, which matters for
regulatory text where clause numbering and tables carry legal meaning.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pymupdf4llm
from concurrent.futures import ProcessPoolExecutor, as_completed
import os


@dataclass
class ParsedDocument:
    doc_id: str
    regulator: str
    title: str
    pages: list[dict[str, Any]]  # [{page_num, text}]
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalise_md_output(md_out: Any) -> list[dict[str, Any]]:
    """pymupdf4llm returns a list when page_chunks=True, else a string."""
    if isinstance(md_out, list):
        pages = []
        for i, page in enumerate(md_out):
            pages.append(
                {
                    "page_num": page.get("metadata", {}).get("page", i) + 1,
                    "text": page.get("text", "") or "",
                }
            )
        return pages
    return [{"page_num": 1, "text": str(md_out)}]


def parse_pdf(pdf_path: Path, metadata: dict[str, Any]) -> ParsedDocument:
    pages = _normalise_md_output(
        pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    )
    return ParsedDocument(
        doc_id=pdf_path.stem,
        regulator=metadata.get("regulator", "UNKNOWN"),
        title=metadata.get("title", pdf_path.stem),
        pages=pages,
        metadata=metadata,
    )


def discover_pdfs(raw_dir: Path) -> Iterable[tuple[Path, dict[str, Any]]]:
    """Walk raw/{regulator}/*.pdf and yield (path, metadata) pairs.

    The regulator is inferred from the parent directory name; title defaults
    to the filename stem. This lets users just drop PDFs into the right
    folder without maintaining a CSV.
    """
    for regulator_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for pdf in sorted(regulator_dir.rglob("*.pdf")):
            yield pdf, {
                "regulator": regulator_dir.name,
                "title": pdf.stem,
                "source_path": str(pdf),
            }


def _worker_parse_pdf(task: tuple[Path, dict[str, Any], Path]) -> Path | None:
    pdf_path, meta, out_file = task
    try:
        doc = parse_pdf(pdf_path, meta)
        out_file.write_text(json.dumps(asdict(doc), indent=2))
        return out_file
    except Exception as e:
        print(f"  [ERROR] Failed to parse {pdf_path.name}: {e}")
        return None

def parse_all_pdfs(raw_dir: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tasks = []
    already_done = []
    
    for pdf_path, meta in discover_pdfs(raw_dir):
        out_file = output_dir / f"{pdf_path.stem}.json"
        if out_file.exists():
            already_done.append(out_file)
            continue
        tasks.append((pdf_path, meta, out_file))

    if not tasks:
        return already_done

    print(f"      found {len(tasks)} new PDFs to parse using {os.cpu_count() or 4} workers...")
    
    written = list(already_done)
    # Use ProcessPoolExecutor for CPU-bound PDF parsing
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 1)) as executor:
        futures = {executor.submit(_worker_parse_pdf, task): task for task in tasks}
        for future in as_completed(futures):
            res = future.result()
            if res:
                written.append(res)
                
    return written
