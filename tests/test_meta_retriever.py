"""Tests for MetaRetriever -- regulator filtering + round-robin diversification."""
from src.retrieval.meta_retriever import MetaRetriever, _round_robin_by_regulator


class _FakeHybrid:
    def __init__(self, hits):
        self._hits = hits

    def retrieve(self, query, final_k=40, **kwargs):  # noqa: ARG002
        return list(self._hits[:final_k])


def _hit(cid, regulator):
    return {"chunk_id": cid, "text": cid, "metadata": {"regulator": regulator, "doc_id": cid}, "score": 1.0}


def test_regulator_hint_filters_results():
    pool = [
        _hit("a", "RBI"), _hit("b", "SEBI"), _hit("c", "RBI"),
        _hit("d", "IRDAI"), _hit("e", "RBI"),
    ]
    meta = MetaRetriever(_FakeHybrid(pool))
    rbi_only = meta.retrieve("q", regulator_hint="RBI", final_k=5)
    assert [h["chunk_id"] for h in rbi_only] == ["a", "c", "e"]


def test_hint_is_case_insensitive():
    pool = [_hit("a", "RBI"), _hit("b", "SEBI")]
    meta = MetaRetriever(_FakeHybrid(pool))
    assert [h["chunk_id"] for h in meta.retrieve("q", regulator_hint="rbi")] == ["a"]


def test_unhinted_path_diversifies_across_regulators():
    # Pool heavily dominated by RBI; round-robin should surface SEBI before
    # taking the second RBI hit.
    pool = [
        _hit("r1", "RBI"), _hit("r2", "RBI"), _hit("r3", "RBI"),
        _hit("s1", "SEBI"), _hit("i1", "IRDAI"),
    ]
    meta = MetaRetriever(_FakeHybrid(pool))
    top3 = [h["chunk_id"] for h in meta.retrieve("q", final_k=3)]
    regulators = {h[0] for h in top3}  # "r", "s", "i"
    assert regulators == {"r", "s", "i"}


def test_round_robin_preserves_within_bucket_order():
    pool = [_hit("r1", "RBI"), _hit("r2", "RBI"), _hit("s1", "SEBI")]
    out = _round_robin_by_regulator(pool, final_k=3)
    # RBI first (first seen), then SEBI, then back to RBI.
    assert [h["chunk_id"] for h in out] == ["r1", "s1", "r2"]


def test_diversify_false_returns_raw_pool_order():
    pool = [_hit("r1", "RBI"), _hit("r2", "RBI"), _hit("s1", "SEBI")]
    meta = MetaRetriever(_FakeHybrid(pool))
    out = meta.retrieve("q", final_k=3, diversify=False)
    assert [h["chunk_id"] for h in out] == ["r1", "r2", "s1"]
