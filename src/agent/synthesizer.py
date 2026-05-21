"""Multi-hop orchestrator with per-subagent context isolation.

Design note (see DESIGN.md §"Per-subagent context isolation"):

Each role -- classifier, planner, per-hop retriever+generator, final
synthesiser -- runs with its own stable system prompt and its own client
instance. There is no shared conversation history. The only information
that crosses role boundaries is explicit structured data: the planner's
list of sub-questions, each sub-answer's text and passages, and the unified
passage pool the synthesiser cites into.

This mirrors the isolation pattern documented in modern multi-agent
frameworks (LangGraph, AutoGen, CrewAI), where each agent has a minimal
context budget tailored to its role.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from src.config import DEFAULT_GEN_MODEL, REFUSAL_MARKER
from src.generation.citation_validator import validate_citations
from src.generation.generator import RAGGenerator, RAGResponse
from src.generation.llm_clients import get_client
from src.generation.prompts import SYSTEM_SYNTHESIZER, build_synthesizer_user_prompt
from src.agent.classifier import QueryClassifier
from src.agent.planner import QueryPlanner


@dataclass
class MultiHopResponse:
    query: str
    sub_questions: list[str]
    sub_responses: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    passages: list[dict[str, Any]] = field(default_factory=list)
    citation_report: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    latency_ms: int = 0
    is_refusal: bool = False
    # Per-role aggregated usage so we can see which subagent costs what.
    usage: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgenticRAG:
    def __init__(
        self,
        generator: RAGGenerator | None = None,
        classifier: QueryClassifier | None = None,
        planner: QueryPlanner | None = None,
        model_id: str = DEFAULT_GEN_MODEL,
    ):
        # Each role gets its own client instance. While they may share the
        # same underlying model, the cache-stable system prompts differ, so
        # isolating clients keeps each role's cache prefix independent.
        self.generator = generator or RAGGenerator(model_id=model_id)
        self.classifier = classifier or QueryClassifier(model_id=model_id)
        self.planner = planner or QueryPlanner(model_id=model_id)
        self.model_id = model_id
        self._synth_client = get_client(model_id)

    # ------------------------------------------------------------------
    def answer(self, query: str) -> RAGResponse | MultiHopResponse:
        label = self.classifier.classify(query)
        if label == "simple":
            return self.generator.answer(query)
        return self._answer_multi_hop(query)

    # ------------------------------------------------------------------
    def _answer_multi_hop(self, query: str) -> MultiHopResponse:
        t0 = time.perf_counter()

        # 1) Plan: isolated context, only sees the question text.
        sub_questions = self.planner.plan(query)

        # 2) Per-hop retrieve+generate: each hop runs the simple RAG
        #    pipeline with its own fresh context. Hops are independent so
        #    we parallelise them via a thread pool.
        with ThreadPoolExecutor(max_workers=min(8, len(sub_questions))) as executor:
            sub_responses: list[RAGResponse] = list(executor.map(self.generator.answer, sub_questions))

        # 3) Build unified passage pool (de-duplicated, stable numbering).
        seen: dict[str, int] = {}
        unified_passages: list[dict[str, Any]] = []
        for resp in sub_responses:
            for p in resp.passages:
                if p["chunk_id"] not in seen:
                    seen[p["chunk_id"]] = len(unified_passages) + 1
                    unified_passages.append(p)

        # 4) Synthesise: isolated context, only sees unified passages +
        #    compact (sub_q, sub_a) pairs. Does not inherit per-hop history.
        sub_pairs = [(resp.query, resp.answer) for resp in sub_responses]
        user_prompt = build_synthesizer_user_prompt(query, sub_pairs, unified_passages)
        synth_llm = self._synth_client.generate(
            system=SYSTEM_SYNTHESIZER,
            user=user_prompt,
            temperature=0.0,
            max_tokens=1200,
        )

        report = validate_citations(synth_llm.text, unified_passages)
        is_refusal = REFUSAL_MARKER.lower() in synth_llm.text.lower()

        # Aggregate usage by role so the eval harness can report per-role cost.
        usage = {
            "synthesizer": synth_llm.usage,
            "sub_hops_total": _sum_usage(r.usage for r in sub_responses),
        }

        return MultiHopResponse(
            query=query,
            sub_questions=sub_questions,
            sub_responses=[r.to_dict() for r in sub_responses],
            final_answer=synth_llm.text,
            passages=unified_passages,
            citation_report={
                "total": report.total_citations,
                "valid": report.valid_citations,
                "invalid": report.invalid_citations,
                "uncited_answer": report.uncited_answer,
                "validity_rate": report.validity_rate,
            },
            model=self.model_id,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            is_refusal=is_refusal,
            usage=usage,
        )


def _sum_usage(usages) -> dict[str, int]:
    total: dict[str, int] = {}
    for u in usages:
        for k, v in (u or {}).items():
            total[k] = total.get(k, 0) + int(v or 0)
    return total
