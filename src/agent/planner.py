"""Multi-hop query planner with isolated context.

The planner runs with its own stable system prompt (SYSTEM_PLANNER) and its
own client instance. It never sees retrieved passages; its only input is the
original question. This keeps its prompt cache-stable and prevents passage
bloat from contaminating decomposition.
"""
from __future__ import annotations

import json
import re

from src.config import DEFAULT_GEN_MODEL
from src.generation.llm_clients import get_client
from src.generation.prompts import SYSTEM_PLANNER, build_planner_user_prompt


def _heuristic_split(query: str) -> list[str]:
    parts = re.split(r"\band\b|\?|;", query, flags=re.IGNORECASE)
    cleaned = [p.strip(" ,.") for p in parts if p and p.strip()]
    return [p if p.endswith("?") else f"{p}?" for p in cleaned]


class QueryPlanner:
    def __init__(self, model_id: str = DEFAULT_GEN_MODEL):
        self._model_id = model_id
        self._client = None

    def _llm(self):
        if self._client is None:
            self._client = get_client(self._model_id)
        return self._client

    def plan(self, query: str, max_sub_questions: int = 4) -> list[str]:
        result = self._llm().generate(
            system=SYSTEM_PLANNER,
            user=build_planner_user_prompt(query),
            temperature=0.0,
            max_tokens=256,
        )
        text = re.sub(r"^```(?:json)?|```$", "", result.text.strip(), flags=re.MULTILINE).strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list) and all(isinstance(s, str) for s in parsed):
                return parsed[:max_sub_questions] or [query]
        except json.JSONDecodeError:
            pass
        sub = _heuristic_split(query)
        return sub[:max_sub_questions] if sub else [query]
