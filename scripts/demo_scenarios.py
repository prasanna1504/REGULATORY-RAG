"""Demo: 4 scenarios showing RegulatoryRAG powered by Gemini 2.0 Flash.

Run:
    python scripts/demo_scenarios.py

Scenarios:
  1. Basic RBI lookup      — simple fact retrieval with citations
  2. SEBI filtered query   — regulator-scoped retrieval
  3. Multi-regulator NBFC  — cross-corpus synthesis
  4. Guardrail / refusal   — system refuses to hallucinate out-of-scope info
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_GEN_MODEL
from src.generation.generator import RAGGenerator

# --------------------------------------------------------------------------- #
# Terminal colours (ANSI)
# --------------------------------------------------------------------------- #
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
DIM    = "\033[2m"
BLUE   = "\033[94m"
MAGENTA = "\033[95m"

BAR = CYAN + "─" * 72 + RESET

SCENARIO_COLORS = [CYAN, GREEN, YELLOW, MAGENTA]

SCENARIOS = [
    {
        "title": "Scenario 1 — Basic RBI Fact Lookup",
        "tag":   "HYBRID RETRIEVAL + CITATIONS",
        "question": (
            "What are the risk weights for individual housing loans up to "
            "₹30 lakh with an LTV ratio of 85% under RBI prudential norms?"
        ),
        "regulator": "RBI",
    },
    {
        "title": "Scenario 2 — SEBI Filtered Retrieval",
        "tag":   "REGULATOR-SCOPED QUERY",
        "question": (
            "What is the maximum period for an Asset Management Company (AMC) "
            "to disclose the full portfolio of its schemes under SEBI regulations?"
        ),
        "regulator": "SEBI",
    },
    {
        "title": "Scenario 3 — Cross-Regulator NBFC Query",
        "tag":   "MULTI-HOP SYNTHESIS",
        "question": (
            "What are the combined reporting obligations for a Non-Banking Financial "
            "Company (NBFC) that also functions as an insurance broker under both "
            "RBI and IRDAI regulations?"
        ),
        "regulator": None,
    },
    {
        "title": "Scenario 4 — Citation Guardrail (Refusal Test)",
        "tag":   "HALLUCINATION GUARD",
        "question": (
            "Does SEBI allow foreign investors to participate in the RBI's "
            "'Retail Direct' scheme without a PAN card?"
        ),
        "regulator": None,
    },
]


def _wrap(text: str, width: int = 68, indent: str = "  ") -> str:
    words = text.split()
    lines, line = [], []
    length = 0
    for w in words:
        if length + len(w) + 1 > width:
            lines.append(indent + " ".join(line))
            line, length = [w], len(w)
        else:
            line.append(w)
            length += len(w) + 1
    if line:
        lines.append(indent + " ".join(line))
    return "\n".join(lines)


def run_demo() -> None:
    print(f"\n{BAR}")
    print(f"{BOLD}{CYAN}  RegulatoryRAG — Llama 3.3 70B (Groq) Demo  {RESET}  {DIM}model: {DEFAULT_GEN_MODEL}{RESET}")
    print(f"{BAR}\n")

    print(f"  {DIM}Loading retriever + reranker (first call may take ~30 s for model download)…{RESET}\n")

    rag = RAGGenerator(model_id=DEFAULT_GEN_MODEL, use_reranker=True)

    for idx, sc in enumerate(SCENARIOS):
        color = SCENARIO_COLORS[idx]
        print(f"{BAR}")
        print(f"{BOLD}{color}  {sc['title']}{RESET}  {DIM}[{sc['tag']}]{RESET}")
        print(f"{BAR}")

        print(f"\n{BOLD}  Question:{RESET}")
        print(_wrap(sc["question"]))
        if sc["regulator"]:
            print(f"\n  {DIM}Regulator filter: {sc['regulator']}{RESET}")

        print(f"\n  {DIM}Running…{RESET}", end="", flush=True)
        t0 = time.perf_counter()

        try:
            resp = rag.answer(sc["question"], regulator_hint=sc["regulator"])
        except Exception as exc:  # noqa: BLE001
            print(f"\n  {RED}ERROR: {exc}{RESET}\n")
            continue

        elapsed = time.perf_counter() - t0

        refusal_label = f"  {RED}⚠  REFUSAL — system declined (correct behaviour){RESET}\n" if resp.is_refusal else ""

        print(f"\r  {DIM}Done in {elapsed:.1f}s{RESET}              ")
        print(f"\n{BOLD}  Answer:{RESET}")
        print(_wrap(resp.answer, width=68))

        if refusal_label:
            print(f"\n{refusal_label}")

        print(f"\n{BOLD}  Citations:{RESET}  "
              f"total={resp.citation_report.total_citations}  "
              f"{GREEN}valid={resp.citation_report.valid_citations}{RESET}  "
              f"{RED}invalid={resp.citation_report.invalid_citations}{RESET}")

        print(f"\n{BOLD}  Sources retrieved:{RESET}")
        for i, p in enumerate(resp.passages[:3], 1):
            meta = p["metadata"]
            rerank = f"  rerank={p.get('rerank_score', 0):.3f}" if "rerank_score" in p else ""
            print(f"  [{i}] {BLUE}{meta.get('regulator','')} — {meta.get('title','')[:55]}{RESET}"
                  f"  (p.{meta.get('page_num','?')}){DIM}{rerank}{RESET}")

        print(f"\n  {DIM}latency={resp.latency_ms}ms  "
              f"(retrieval={resp.retrieval_latency_ms}ms, gen={resp.generation_latency_ms}ms)  "
              f"tokens={resp.usage}{RESET}\n")

    print(f"{BAR}")
    print(f"{BOLD}{GREEN}  All 4 scenarios complete.{RESET}")
    print(f"{BAR}\n")


if __name__ == "__main__":
    run_demo()
