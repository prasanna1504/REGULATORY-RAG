from src.ingestion.chunker import chunk_document, count_tokens


def _make_doc(text: str) -> dict:
    return {
        "doc_id": "TEST",
        "regulator": "RBI",
        "title": "Test Doc",
        "metadata": {"regulator": "RBI", "title": "Test Doc"},
        "pages": [{"page_num": 1, "text": text}],
    }


def test_chunk_small_document_fits_in_one_chunk():
    doc = _make_doc("This is a short regulatory paragraph about NBFC rules.")
    chunks = chunk_document(doc, chunk_size=512, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "TEST_0000"
    assert chunks[0].doc_id == "TEST"
    assert chunks[0].token_count == count_tokens(chunks[0].text)


def test_chunk_respects_size_budget_for_long_document():
    # ~3000 tokens of filler.
    big_text = "\n\n".join(f"Section {i}. {'word ' * 60}" for i in range(50))
    doc = _make_doc(big_text)
    chunks = chunk_document(doc, chunk_size=512, overlap=50)
    assert len(chunks) > 1
    # Every chunk should respect the budget (allow tiny overshoot from decode roundtrip).
    assert all(c.token_count <= 600 for c in chunks)
    # Chunk ids are sequential and zero-padded.
    ids = [c.chunk_id for c in chunks]
    assert ids == sorted(ids)


def test_chunk_splits_oversize_single_section():
    # A section with no internal structure bigger than the chunk size forces
    # the sliding-window fallback.
    oversize = "word " * 2000
    doc = _make_doc(oversize)
    chunks = chunk_document(doc, chunk_size=512, overlap=50)
    assert len(chunks) > 1
