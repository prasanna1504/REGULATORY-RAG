"""Tests for retrieval components that don't require model downloads."""
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.preprocessor import expand_acronyms, preprocess_query


class _FakeRetriever:
    def __init__(self, hits):
        self._hits = hits

    def retrieve(self, query, k=20):  # noqa: ARG002
        return list(self._hits)


def _hit(cid, score=0.5):
    return {"chunk_id": cid, "text": cid, "metadata": {"doc_id": cid}, "score": score}


def test_preprocessor_expands_nbfc():
    out = expand_acronyms("Can an NBFC charge a prepayment penalty?")
    assert "NBFC (Non-Banking Financial Company)" in out


def test_preprocessor_does_not_double_expand():
    out = expand_acronyms("NBFC (Non-Banking Financial Company) rules")
    # Already contains the expansion -> should not get wrapped twice.
    assert out.count("Non-Banking Financial Company") == 1


def test_preprocess_query_strips_whitespace():
    assert preprocess_query("  hello RBI  ") == "hello RBI (Reserve Bank of India)"


def test_rrf_fuses_rankings():
    dense = _FakeRetriever([_hit("A"), _hit("B"), _hit("C")])
    sparse = _FakeRetriever([_hit("B"), _hit("D"), _hit("A")])
    hybrid = HybridRetriever(dense=dense, sparse=sparse, k_rrf=60)

    results = hybrid.retrieve("q", top_k_dense=3, top_k_sparse=3, final_k=5)
    ids = [r["chunk_id"] for r in results]

    # A appears rank 1 in dense + rank 3 in sparse; B appears rank 2 in dense + 1 in sparse.
    # Both should rank above C and D, which appear in only one ranker.
    assert set(ids[:2]) == {"A", "B"}
    assert "C" in ids and "D" in ids

    # B (ranks 2 + 1) beats A (ranks 1 + 3) under RRF because 1/62+1/61 > 1/61+1/63.
    rrf = {r["chunk_id"]: r["score"] for r in results}
    assert rrf["B"] > rrf["A"]
    assert results[0]["retriever"] == "hybrid"
    assert set(results[0]["sources"]) <= {"dense", "sparse"}
