"""Run the eval harness against the gold question set.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --model anthropic:claude-3-5-haiku-latest --no-judge
    python scripts/run_eval.py --no-rerank --out results/baseline.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_GEN_MODEL, EVAL_DIR, JUDGE_MODEL, RESULTS_DIR  # noqa: E402
from src.evaluation.runner import EvalConfig, evaluate, load_gold, save_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=EVAL_DIR / "gold_questions.json")
    parser.add_argument("--model", default=DEFAULT_GEN_MODEL)
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Defaults to results/<model>_<rerank|norerank>.json",
    )
    args = parser.parse_args()

    if not args.gold.exists():
        raise SystemExit(
            f"No gold set at {args.gold}. Create one -- see data/eval/gold_questions.example.json for the schema."
        )

    cfg = EvalConfig(
        model_id=args.model,
        use_reranker=not args.no_rerank,
        top_k=args.top_k,
        run_judge=not args.no_judge,
        judge_model_id=args.judge_model,
    )

    report = evaluate(load_gold(args.gold), cfg)

    out = args.out
    if out is None:
        tag = "rerank" if cfg.use_reranker else "norerank"
        safe_model = args.model.replace(":", "_").replace("/", "_")
        out = RESULTS_DIR / f"{safe_model}_{tag}.json"

    save_report(report, out)
    agg = report["aggregate_retrieval"]
    print(f"\nSaved report to {out}")
    print(f"Aggregate retrieval: {agg}")


if __name__ == "__main__":
    main()
