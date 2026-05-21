"""End-to-end RAG generator tying retrieval + LLM + citation validation.

Pipeline for a simple query:
    query
      -> preprocess (acronym expansion)
      -> hybrid retrieval (BM25 + dense, fused via RRF)
      -> cross-encoder rerank -> top K passages
      -> grounded generation (cache-stable system prompt + dynamic user msg)
      -> citation validation

Optionally the hybrid retriever can be wrapped in a MetaRetriever to route
queries by regulator (see DESIGN.md §"Meta-retriever routing").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.config import DEFAULT_GEN_MODEL, RERANK_TOP_K, REFUSAL_MARKER
from src.generation.citation_validator import CitationReport, validate_citations
from src.generation.llm_clients import LLMResult, get_client
from src.generation.prompts import SYSTEM_RAG, build_rag_user_prompt
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.meta_retriever import MetaRetriever
from src.retrieval.preprocessor import preprocess_query
from src.retrieval.reranker import Reranker


@dataclass
class RAGResponse:
    query: str
    preprocessed_query: str
    answer: str
    passages: list[dict[str, Any]]
    citation_report: CitationReport
    is_refusal: bool
    model: str
    usage: dict[str, int]
    latency_ms: int
    retrieval_latency_ms: int
    generation_latency_ms: int
    regulator_hint: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    candidate_passages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "preprocessed_query": self.preprocessed_query,
            "answer": self.answer,
            "passages": self.passages,
            "citations": {
                "total": self.citation_report.total_citations,
                "valid": self.citation_report.valid_citations,
                "invalid": self.citation_report.invalid_citations,
                "uncited_answer": self.citation_report.uncited_answer,
                "validity_rate": self.citation_report.validity_rate,
            },
            "is_refusal": self.is_refusal,
            "regulator_hint": self.regulator_hint,
            "model": self.model,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
            "retrieval_latency_ms": self.retrieval_latency_ms,
            "generation_latency_ms": self.generation_latency_ms,
            **self.extra,
        }


class RAGGenerator:
    def __init__(
        self,
        retriever: MetaRetriever | HybridRetriever | None = None,
        reranker: Reranker | None = None,
        model_id: str = DEFAULT_GEN_MODEL,
        top_k: int = RERANK_TOP_K,
        use_reranker: bool = True,
    ):
        base = retriever or HybridRetriever()
        # Always wrap in the meta-retriever so the caller can pass a
        # regulator_hint uniformly. Plain HybridRetriever without a hint
        # behaves identically to before.
        self.retriever: MetaRetriever = (
            base if isinstance(base, MetaRetriever) else MetaRetriever(base)
        )
        self.reranker = reranker if (reranker or not use_reranker) else Reranker()
        self.use_reranker = use_reranker
        self.model_id = model_id
        self.client = get_client(model_id)
        self.top_k = top_k

    # ------------------------------------------------------------------
    def retrieve(
        self, query: str, regulator_hint: str | None = None
    ) -> tuple[str, list[dict[str, Any]], int, list[dict[str, Any]]]:
        """Return (preprocessed_query, passages, latency_ms, candidate_passages).

        ``candidate_passages`` is the pre-rerank pool (up to 20 hits).  When
        the reranker is disabled ``candidate_passages`` is identical to
        ``passages``.
        """
        q = preprocess_query(query)
        t0 = time.perf_counter()
        fused = self.retriever.retrieve(q, regulator_hint=regulator_hint, final_k=20)
        if self.use_reranker and self.reranker is not None:
            passages = self.reranker.rerank(q, fused, top_k=self.top_k)
        else:
            passages = fused[: self.top_k]
        latency = int((time.perf_counter() - t0) * 1000)
        return q, passages, latency, fused

    # ------------------------------------------------------------------
    def generate_from_passages(
        self, query: str, passages: list[dict[str, Any]]
    ) -> LLMResult:
        user_prompt = build_rag_user_prompt(query, passages)
        return self.client.generate(system=SYSTEM_RAG, user=user_prompt, temperature=0.0)

    # ------------------------------------------------------------------
    def answer(self, query: str, regulator_hint: str | None = None) -> RAGResponse:
        t_start = time.perf_counter()

        preprocessed, passages, retrieval_latency, fused_passages = self.retrieve(
            query, regulator_hint=regulator_hint
        )
        llm = self.generate_from_passages(query, passages)
        report = validate_citations(llm.text, passages)
        is_refusal = REFUSAL_MARKER.lower() in llm.text.lower()

        total_latency = int((time.perf_counter() - t_start) * 1000)
        return RAGResponse(
            query=query,
            preprocessed_query=preprocessed,
            answer=llm.text,
            passages=passages,
            citation_report=report,
            is_refusal=is_refusal,
            model=self.model_id,
            usage=llm.usage,
            latency_ms=total_latency,
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=llm.latency_ms,
            regulator_hint=regulator_hint,
            candidate_passages=fused_passages,
        )
