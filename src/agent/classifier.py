"""Simple vs multi-hop classifier with isolated context.

Design note (see DESIGN.md §"Per-subagent context isolation"):
the classifier runs with its *own* stable system prompt (SYSTEM_CLASSIFIER)
and its own client instance. It does not see retrieved passages or sub-answers
-- only the question text. This keeps the classifier prompt cache-stable and
prevents retrieval bloat from leaking into classification latency.
"""
from __future__ import annotations

import re

from src.config import DEFAULT_GEN_MODEL
from src.generation.llm_clients import get_client
from src.generation.prompts import SYSTEM_CLASSIFIER, build_classifier_user_prompt

_MULTI_HOP_HINTS = re.compile(
    r"\b(compare|contrast|versus|vs\.?|difference|both|all three|each|and also|"
    r"while|whereas|in addition)\b",
    re.IGNORECASE,
)

# Phrase-level patterns that unambiguously signal multi-hop intent.
_MULTI_HOP_PHRASES = re.compile(
    r"what is the difference between"
    r"|both rbi and sebi"
    r"|both sebi and irdai"
    r"|both rbi and irdai"
    r"|under rbi and"
    r"|under sebi and"
    r"|under irdai and",
    re.IGNORECASE,
)


def heuristic_label(query: str) -> str | None:
    if query.count("?") >= 2:
        return "multi_hop"
    if _MULTI_HOP_PHRASES.search(query):
        return "multi_hop"
    if _MULTI_HOP_HINTS.search(query):
        return "multi_hop"
    # "how does ... compare" — two distinct keyword anchors in the same query.
    q_lower = query.lower()
    if "how does" in q_lower and "compare" in q_lower:
        return "multi_hop"
    if len(query.split()) <= 12 and query.count("?") <= 1:
        return "simple"
    return None


class QueryClassifier:
    def __init__(self, model_id: str = DEFAULT_GEN_MODEL):
        self._model_id = model_id
        self._client = None

    def _llm(self):
        if self._client is None:
            self._client = get_client(self._model_id)
        return self._client

    def classify(self, query: str) -> str:
        label = heuristic_label(query)
        if label is not None:
            return label
        result = self._llm().generate(
            system=SYSTEM_CLASSIFIER,
            user=build_classifier_user_prompt(query),
            temperature=0.0,
            max_tokens=5,
        )
        return "multi_hop" if "multi" in result.text.strip().lower() else "simple"
