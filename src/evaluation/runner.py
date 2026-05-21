"""End-to-end eval orchestration.

For each gold question: run the RAG pipeline, collect retrieval metrics
against gold chunk ids, collect citation validity from the generator,
and (optionally) run the LLM-as-Judge. Writes a JSON report.

Optimisations over the original sequential implementation:
  - Part A: ThreadPoolExecutor (max 8 workers) parallelises question processing.
  - Part B: Crash-safe checkpointing via a .partial.jsonl sidecar file.
  - Part C: File-based answer cache in data/eval/.cache/ keyed by a SHA-256
            hash of (model_id, question, top_k, use_reranker).
  - Part D: Optional classifier accuracy tracking when the RAG system exposes
            a .classifier attribute and the gold set includes a "type" field.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.evaluation.llm_judge import LLMJudge
from src.evaluation.metrics import aggregate, mrr, ndcg_at_k, recall_at_k
from src.generation.generator import RAGGenerator

# Directory for the file-based answer cache (Part C).
_CACHE_DIR = Path("data/eval/.cache")


@dataclass
class EvalConfig:
    model_id: str
    use_reranker: bool = True
    top_k: int = 5
    run_judge: bool = True
    judge_model_id: str | None = None


def load_gold(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# Part C helpers — file-based answer cache
# ---------------------------------------------------------------------------

def _cache_key(model_id: str, question: str, top_k: int, use_reranker: bool) -> str:
    raw = f"{model_id}|{question}|{top_k}|{use_reranker}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_path(key: str) -> Path:
    return _CACHE_DIR / f"{key}.json"


def _read_cache(key: str) -> dict | None:
    p = _cache_path(key)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _write_cache(key: str, payload: dict) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(key).write_text(json.dumps(payload))


# ---------------------------------------------------------------------------
# Part B helpers — checkpointing
# ---------------------------------------------------------------------------

def _partial_path(output_path: Path) -> Path:
    return output_path.parent / (output_path.name + ".partial.jsonl")


def _load_partial(output_path: Path) -> dict[str, dict]:
    """Return already-completed records keyed by question_id."""
    p = _partial_path(output_path)
    completed: dict[str, dict] = {}
    if not p.exists():
        return completed
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            qid = rec.get("question_id", "")
            if qid:
                completed[qid] = rec
        except json.JSONDecodeError:
            pass
    return completed


def _append_partial(output_path: Path, record: dict, lock: threading.Lock) -> None:
    p = _partial_path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with p.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


def _delete_partial(output_path: Path) -> None:
    p = _partial_path(output_path)
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate(
    gold: list[dict],
    config: EvalConfig,
    output_path: Path | None = None,
) -> dict[str, Any]:
    rag = RAGGenerator(
        model_id=config.model_id,
        top_k=config.top_k,
        use_reranker=config.use_reranker,
    )
    judge = (
        LLMJudge(config.judge_model_id)
        if (config.run_judge and config.judge_model_id)
        else (LLMJudge() if config.run_judge else None)
    )

    # Part B — load already-completed records if a partial file exists.
    completed: dict[str, dict] = {}
    if output_path is not None:
        completed = _load_partial(output_path)

    per_record: list[dict[str, Any]] = list(completed.values())
    retrieval_metrics: list[dict[str, float]] = [r["retrieval"] for r in per_record]

    # Part D — classifier accuracy tracking.
    classifier_correct = 0
    classifier_total = 0
    # Pre-seed from already-completed records if they tracked classifier info.
    for r in per_record:
        if "_classifier_correct" in r:
            classifier_correct += int(r["_classifier_correct"])
            classifier_total += 1

    partial_lock = threading.Lock()

    # Part A — worker function executed per question.
    def _process_question(gold_q: dict) -> dict[str, Any]:
        question = gold_q["question"]
        qid = gold_q.get("question_id", "")

        # Part C — check answer cache before calling the RAG pipeline.
        cache_key = _cache_key(
            config.model_id, question, config.top_k, config.use_reranker
        )
        cached = _read_cache(cache_key)
        if cached is not None:
            # Reconstruct a minimal response-like object from cache.
            class _CachedResponse:
                answer = cached["answer"]
                passages = cached["passages"]
                candidate_passages: list = cached.get("candidate_passages", [])
                is_refusal: bool = False
                citation_report = type(
                    "_CR", (), {
                        "validity_rate": float("nan"),
                        "total_citations": 0,
                        "invalid_citations": [],
                    }
                )()
                usage: dict = {}
                latency_ms: int = 0
                retrieval_latency_ms: int = 0
                generation_latency_ms: int = 0

            response = _CachedResponse()
        else:
            response = rag.answer(question)
            _write_cache(
                cache_key,
                {
                    "answer": response.answer,
                    "passages": response.passages,
                    "candidate_passages": response.candidate_passages,
                },
            )

        # Fix 4c — use candidate_passages for recall@10 / recall@20 if available.
        recall_pool = (
            response.candidate_passages
            if response.candidate_passages
            else response.passages
        )

        rec = {
            "recall@5": recall_at_k(response.passages, gold_q, 5),
            "recall@10": recall_at_k(recall_pool, gold_q, 10),
            "recall@20": recall_at_k(recall_pool, gold_q, 20),
            "mrr": mrr(response.passages, gold_q),
            "ndcg@10": ndcg_at_k(response.passages, gold_q, 10),
        }

        cit = {
            "citation_validity_rate": response.citation_report.validity_rate,
            "citation_total": response.citation_report.total_citations,
            "citation_invalid": len(response.citation_report.invalid_citations),
        }

        judge_scores: dict = {}
        if judge is not None and not response.is_refusal:
            verdict = judge.judge(question, response.answer, response.passages)
            judge_scores = {
                "faithfulness": verdict.faithfulness,
                "relevance": verdict.relevance,
                "hallucination": verdict.hallucination,
            }

        # Part D — classifier accuracy (only when gold has a "type" field).
        classifier_hit: bool | None = None
        gold_type = gold_q.get("type")
        if gold_type and hasattr(rag, "classifier"):
            predicted = rag.classifier.classify(question)
            classifier_hit = predicted == gold_type

        record: dict[str, Any] = {
            "question_id": qid,
            "question": question,
            "type": gold_q.get("type", "simple"),
            "answer": response.answer,
            "is_refusal": response.is_refusal,
            "retrieval": rec,
            "citations": cit,
            "judge": judge_scores,
            "latency_ms": response.latency_ms,
            "retrieval_latency_ms": response.retrieval_latency_ms,
            "generation_latency_ms": response.generation_latency_ms,
            "usage": response.usage,
        }
        if classifier_hit is not None:
            record["_classifier_correct"] = int(classifier_hit)

        # Part B — append to partial file immediately after completion.
        if output_path is not None:
            _append_partial(output_path, record, partial_lock)

        return record, rec, classifier_hit

    # Filter out already-completed question IDs (Part B resume logic).
    remaining = [q for q in gold if q.get("question_id", "") not in completed]

    # Pre-load lazy properties to avoid PyTorch loading race conditions when 8 threads hit them at once.
    if remaining:
        # Pre-load the dense embedder
        try:
            _ = rag.retriever.hybrid.dense.embedder
        except AttributeError:
            pass  # Fallback just in case retriever structure differs
        
        # Pre-load the reranker
        if config.use_reranker:
            _ = rag.reranker.model

    # Part A — run remaining questions in parallel with up to 1 workers to respect 15 RPM limits and macOS stability.
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = {executor.submit(_process_question, q): q for q in remaining}
        with tqdm(total=len(remaining), desc=f"Evaluating {config.model_id}") as pbar:
            for future in as_completed(futures):
                record, rec, classifier_hit = future.result()
                per_record.append(record)
                retrieval_metrics.append(rec)
                if classifier_hit is not None:
                    classifier_correct += int(classifier_hit)
                    classifier_total += 1
                pbar.update(1)

    # Part B — delete partial file on successful completion.
    if output_path is not None:
        _delete_partial(output_path)

    # Aggregate cache + cost stats.
    total_prompt = sum(
        int((r.get("usage") or {}).get("prompt_tokens", 0) or 0) for r in per_record
    )
    total_cached = sum(
        int((r.get("usage") or {}).get("cached_tokens", 0) or 0) for r in per_record
    )
    cache_rate = (total_cached / total_prompt) if total_prompt else 0.0

    agg_retrieval = aggregate(retrieval_metrics)

    # Part D — include classifier accuracy in aggregate if any were tracked.
    if classifier_total > 0:
        agg_retrieval["classifier_accuracy"] = classifier_correct / classifier_total

    return {
        "config": {
            "model_id": config.model_id,
            "use_reranker": config.use_reranker,
            "top_k": config.top_k,
            "run_judge": config.run_judge,
        },
        "aggregate_retrieval": agg_retrieval,
        "aggregate_usage": {
            "prompt_tokens": total_prompt,
            "cached_tokens": total_cached,
            "cache_hit_rate": cache_rate,
            "mean_latency_ms": sum(r["latency_ms"] for r in per_record) / max(len(per_record), 1),
        },
        "records": per_record,
        "timestamp": int(time.time()),
    }


def save_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, default=str))


class EvalRunner:
    """Thin class wrapper around :func:`evaluate` for callers that prefer an
    object-oriented API.  ``EvalRunner(config).run(gold)`` is equivalent to
    ``evaluate(gold, config)``.
    """

    def __init__(self, config: EvalConfig, output_path: Path | None = None):
        self.config = config
        self.output_path = output_path

    def run(self, gold: list[dict]) -> dict[str, Any]:
        return evaluate(gold, self.config, output_path=self.output_path)
