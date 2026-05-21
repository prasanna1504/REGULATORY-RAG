"""Unit tests for the HF dataset loader's deterministic logic.

These tests don't hit the network -- they exercise the id hashing and
metadata shaping functions directly.
"""
from src.ingestion.hf_dataset_loader import (
    _filename_stem,
    _row_metadata,
    chunk_id_for,
)


def test_filename_stem_strips_pdf_suffix():
    assert _filename_stem("RBI_2020_123.pdf") == "RBI_2020_123"
    assert _filename_stem("RBI_2020_123.PDF") == "RBI_2020_123"


def test_filename_stem_replaces_whitespace_and_path_separators():
    assert _filename_stem("some folder/doc name.pdf") == "some_folder_doc_name"
    assert _filename_stem("") == "UNKNOWN_DOC"


def test_chunk_id_is_deterministic():
    a = chunk_id_for("RBI_2020_123.pdf", "some passage text")
    b = chunk_id_for("RBI_2020_123.pdf", "some passage text")
    assert a == b
    assert a.startswith("RBI_2020_123_")


def test_chunk_id_is_content_sensitive():
    a = chunk_id_for("doc.pdf", "text one")
    b = chunk_id_for("doc.pdf", "text two")
    assert a != b


def test_chunk_id_is_filename_sensitive():
    a = chunk_id_for("doc_a.pdf", "same text")
    b = chunk_id_for("doc_b.pdf", "same text")
    assert a != b


def test_row_metadata_preserves_useful_fields():
    row = {
        "document": "RBI Circular 2020-123",
        "filename": "RBI_2020_123.pdf",
        "regulation_area": "Banking",
        "applicable_to": "All scheduled commercial banks",
        "issued_on": "2020-04-29",
        "key_topics": ["COVID-19", "Regulatory returns"],
        "is_table": False,
    }
    meta = _row_metadata(row)
    assert meta["regulator"] == "RBI"
    assert meta["title"] == "RBI Circular 2020-123"
    assert meta["filename"] == "RBI_2020_123.pdf"
    assert meta["issued_on"] == "2020-04-29"
    assert meta["key_topics"] == ["COVID-19", "Regulatory returns"]
    assert meta["source"].startswith("hf:")


def test_row_metadata_handles_missing_fields():
    meta = _row_metadata({})
    assert meta["regulator"] == "RBI"
    assert meta["key_topics"] == []
    assert meta["is_table"] is False
