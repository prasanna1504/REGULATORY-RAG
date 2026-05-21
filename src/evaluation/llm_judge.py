"""LLM-as-Judge: faithfulness, relevance, hallucination severity.

Uses a stronger model than the system under evaluation (GPT-4o by default)
to reduce judge bias. Manual calibration on ~20 samples is recommended
before trusting the scores downstream.

Each judge axis uses the same static SYSTEM_JUDGE prompt so the cache
prefix is stable across the three calls.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from src.config import JUDGE_MODEL
from src.generation.llm_clients import get_client
from src.generation.prompts import (
    SYSTEM_JUDGE,
    build_judge_faithfulness_prompt,
    build_judge_hallucination_prompt,
    build_judge_relevance_prompt,
)


_CODE_FENCE_RE = re.compile(r"^```(?:json)?|```$", re.MULTILINE)


def _parse_json(text: str) -> dict[str, Any]:
    stripped = _CODE_FENCE_RE.sub("", text).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


@dataclass
class JudgeVerdict:
    faithfulness: dict[str, Any]
    relevance: dict[str, Any]
    hallucination: dict[str, Any]


class LLMJudge:
    def __init__(self, model_id: str = JUDGE_MODEL):
        self.client = get_client(model_id)
        self.model_id = model_id

    def _passages_as_context(self, passages: list[dict]) -> str:
        return "\n\n".join(
            f"[Source {i+1}] {p.get('metadata', {}).get('title','')}:\n{p['text']}"
            for i, p in enumerate(passages)
        )

    def judge(self, question: str, answer: str, passages: list[dict]) -> JudgeVerdict:
        context = self._passages_as_context(passages)

        f_future = self.client.generate(
            system=SYSTEM_JUDGE,
            user=build_judge_faithfulness_prompt(context, answer),
            temperature=0.0,
            max_tokens=200,
        )
        r_future = self.client.generate(
            system=SYSTEM_JUDGE,
            user=build_judge_relevance_prompt(question, answer),
            temperature=0.0,
            max_tokens=200,
        )
        h_future = self.client.generate(
            system=SYSTEM_JUDGE,
            user=build_judge_hallucination_prompt(context, answer),
            temperature=0.0,
            max_tokens=300,
        )
        faith_result = f_future
        rel_result = r_future
        hall_result = h_future

        return JudgeVerdict(
            faithfulness=_parse_json(faith_result.text),
            relevance=_parse_json(rel_result.text),
            hallucination=_parse_json(hall_result.text),
        )
