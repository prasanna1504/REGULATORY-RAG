"""Regulator-aware meta-retriever.

Instead of exposing three separate per-regulator retrievers to the agent,
this module wraps the hybrid retriever with an optional ``regulator_hint``.
When the hint is set, results are filtered to that regulator; otherwise
the retriever returns a diversified top-K that guarantees coverage across
regulators whenever the unfiltered pool contains relevant hits from more
than one.

Primary sources informing this design:

  - Reciprocal Rank Fusion (Cormack et al., SIGIR 2009): the underlying
    score-blind combiner we keep from the simple HybridRetriever.
  - "Diversified retrieval" / MMR-style coverage (Carbonell & Goldstein 1998):
    the principle behind the per-regulator quota used in the unhinted path.
  - Model Context Protocol (MCP) tool-routing pattern (modelcontextprotocol.io):
    motivates exposing one meta-tool instead of N per-regulator tools.

Measurable effect to look at in the eval harness:

  - Recall@5 with regulator_hint="RBI" on RBI-only questions vs. unhinted
  - Coverage@K (fraction of questions whose gold regulators all appear in top-K)
"""
from __future__ import annotations

import concurrent.futures
from collections import OrderedDict
from typing import Any

from src.config import REGULATORS
from src.retrieval.hybrid import HybridRetriever


class MetaRetriever:
    """One retriever to rule them all.

    Parameters
    ----------
    hybrid:
        An initialised :class:`HybridRetriever`.
    default_regulators:
        Which regulators to keep when no hint is passed. Defaults to all three.
    """

    def __init__(
        self,
        hybrid: HybridRetriever | None = None,
        default_regulators: tuple[str, ...] = REGULATORS,
    ):
        self.hybrid = hybrid or HybridRetriever()
        self.default_regulators = tuple(default_regulators)

    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        regulator_hint: str | None = None,
        final_k: int = 20,
        pool_k: int = 40,
        diversify: bool = True,
    ) -> list[dict[str, Any]]:
        """Return up to ``final_k`` chunks.

        If ``regulator_hint`` matches one of the configured regulators the
        result is hard-filtered to that regulator. Otherwise, if
        ``diversify=True`` the top slots are filled round-robin across the
        regulators present in the pool, so a question that spans RBI + SEBI
        never gets starved by whichever regulator has the louder corpus.
        """
        pool = self.hybrid.retrieve(query, final_k=pool_k)

        if regulator_hint:
            hint = regulator_hint.upper()
            filtered = [p for p in pool if (p.get("metadata", {}).get("regulator", "").upper() == hint)]
            return filtered[:final_k]

        if not diversify:
            return pool[:final_k]

        return _round_robin_by_regulator(pool, final_k)

    # ------------------------------------------------------------------
    def retrieve_per_regulator(
        self, query: str, per_regulator_k: int = 5
    ) -> dict[str, list[dict[str, Any]]]:
        """Parallel fan-out: run the retrieval once per regulator.

        Useful for multi-hop planning when the planner has already identified
        a regulator-specific sub-question.
        """
        def _fetch(reg: str) -> tuple[str, list[dict[str, Any]]]:
            return reg, self.retrieve(
                query, regulator_hint=reg, final_k=per_regulator_k, pool_k=per_regulator_k * 4
            )

        out: dict[str, list[dict[str, Any]]] = {}
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = {executor.submit(_fetch, reg): reg for reg in self.default_regulators}
            for future in concurrent.futures.as_completed(futures):
                reg, results = future.result()
                out[reg] = results
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _round_robin_by_regulator(pool: list[dict[str, Any]], final_k: int) -> list[dict[str, Any]]:
    """Fill ``final_k`` slots round-robin across regulator buckets.

    Preserves within-bucket RRF order so we don't upset the base ranker.
    """
    buckets: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
    for hit in pool:
        reg = (hit.get("metadata", {}).get("regulator") or "UNKNOWN").upper()
        buckets.setdefault(reg, []).append(hit)

    result: list[dict[str, Any]] = []
    while len(result) < final_k and any(buckets.values()):
        for reg in list(buckets):
            if not buckets[reg]:
                continue
            result.append(buckets[reg].pop(0))
            if len(result) >= final_k:
                break
    return result
