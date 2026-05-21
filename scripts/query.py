"""Ask a regulatory question from the command line.

Usage:
    python scripts/query.py "Can an NBFC charge prepayment penalty on floating rate loans?"
    python scripts/query.py --model anthropic:claude-3-5-haiku-latest "..."
    python scripts/query.py --no-rerank "..."
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_GEN_MODEL, SUPPORTED_MODELS  # noqa: E402
from src.generation.generator import RAGGenerator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", help="The regulatory question to answer")
    parser.add_argument(
        "--model",
        default=DEFAULT_GEN_MODEL,
        help=f"Model id 'provider:name'. Known: {', '.join(SUPPORTED_MODELS)}",
    )
    parser.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranker")
    parser.add_argument("--json", action="store_true", help="Emit the full response as JSON")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--regulator",
        choices=["RBI", "SEBI", "IRDAI"],
        default=None,
        help="Restrict retrieval to one regulator's corpus",
    )
    args = parser.parse_args()

    rag = RAGGenerator(
        model_id=args.model,
        top_k=args.top_k,
        use_reranker=not args.no_rerank,
    )
    response = rag.answer(args.question, regulator_hint=args.regulator)

    if args.json:
        print(json.dumps(response.to_dict(), indent=2, default=str))
        return

    print(f"\n=== Question ===\n{response.query}\n")
    print(f"=== Answer ({response.model}) ===\n{response.answer}\n")
    print("=== Citations ===")
    print(
        f"  total={response.citation_report.total_citations} "
        f"valid={response.citation_report.valid_citations} "
        f"invalid={response.citation_report.invalid_citations} "
        f"refusal={response.is_refusal}"
    )
    print("\n=== Passages used ===")
    for i, p in enumerate(response.passages, start=1):
        meta = p["metadata"]
        rerank = f" rerank={p.get('rerank_score', 0):.3f}" if "rerank_score" in p else ""
        print(
            f"[{i}] {meta.get('regulator','')} — {meta.get('title','')} "
            f"(p.{meta.get('page_num','?')}) "
            f"id={p['chunk_id']}{rerank}"
        )
    print(
        f"\nlatency total={response.latency_ms}ms "
        f"(retrieval={response.retrieval_latency_ms}ms, "
        f"gen={response.generation_latency_ms}ms) "
        f"tokens={response.usage}"
    )


if __name__ == "__main__":
    main()
