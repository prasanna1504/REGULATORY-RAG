"""Prompt templates with explicit static/dynamic boundaries.

Design note (see DESIGN.md §"Cache-friendly prompts"):

Every system prompt in this module is **static** across sessions. The dynamic
portion of every request -- retrieved passages, sub-answers, candidate
questions -- lives only in the *user* message. This matches the boundary
that Anthropic and OpenAI prompt caches exploit:

  - Anthropic: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
    (requires explicit cache_control markers on stable prefixes)
  - OpenAI:    https://platform.openai.com/docs/guides/prompt-caching
    (automatic for prefixes >= 1024 tokens)

Reordering any of the SYSTEM_* constants below, or inlining dynamic values
into them, will break cache hits and silently inflate cost and latency.
"""
from __future__ import annotations

from src.config import REFUSAL_MARKER


# ---------------------------------------------------------------------------
# STATIC system prompts (cached prefix)
# ---------------------------------------------------------------------------

SYSTEM_RAG = f"""You are a regulatory compliance assistant for Indian financial services.
You answer questions about RBI, SEBI and IRDAI regulations.

RULES (do not break any):
1. Ground every factual claim in the PROVIDED PASSAGES only. Never rely on prior knowledge.
2. Cite each claim inline using the marker [Source N] where N is the passage number shown in context.
3. If the passages do not contain enough information to answer, respond exactly:
   "{REFUSAL_MARKER}"
4. Prefer quoting exact regulatory language for clause numbers, thresholds and dates.
5. If the passages appear to contradict each other, surface the conflict explicitly rather than guessing.
"""

SYSTEM_CLASSIFIER = """You are a concise binary classifier for regulatory questions.
Output exactly one word: 'simple' or 'multi_hop'. No prose, no punctuation.

Definitions:
- simple   -> the question can be answered from a single regulatory section
- multi_hop -> the question requires combining two or more distinct regulations or clauses
"""

SYSTEM_PLANNER = """You decompose compound regulatory questions into focused sub-questions.

Output strict JSON: an array of 2 to 4 strings, each a self-contained sub-question
answerable from a single regulatory section. Preserve the original intent.
Do not add prose, code fences, or explanations outside the JSON array.
"""

SYSTEM_SYNTHESIZER = f"""You synthesise multiple partial regulatory answers into one final answer.

You receive:
  - A unified list of [Source N] passages (the evidence pool)
  - Partial answers, each with its own [Source N] citations in its local numbering

RULES (do not break any):
1. Use only passages from the unified [Source N] list. Do not invent sources.
2. Renumber citations so they point into the unified list, not the sub-answers' local numbering.
3. If sub-answers contradict each other, call out the conflict and cite both sides.
4. If the unified evidence is insufficient, respond exactly: "{REFUSAL_MARKER}"
"""

SYSTEM_JUDGE = "You are a rigorous automated judge. Output strict JSON only. No prose outside the JSON object."


# ---------------------------------------------------------------------------
# DYNAMIC user-message builders (never cached)
# ---------------------------------------------------------------------------

def build_rag_user_prompt(query: str, passages: list[dict]) -> str:
    context_blocks = []
    for i, p in enumerate(passages, start=1):
        meta = p.get("metadata", {})
        header = (
            f"[Source {i}] {meta.get('regulator','')} — "
            f"{meta.get('title','')} (p.{meta.get('page_num','?')}) "
            f"[chunk_id={p.get('chunk_id','')}]"
        )
        context_blocks.append(f"{header}\n{p['text']}")
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no passages retrieved)"

    return (
        "PROVIDED PASSAGES:\n"
        f"{context}\n\n"
        f"QUESTION: {query}\n\n"
        "Answer with inline [Source N] citations. If insufficient, use the refusal template."
    )


def build_classifier_user_prompt(query: str) -> str:
    return f"Question: {query}\n\nClassification:"


def build_planner_user_prompt(query: str) -> str:
    return f"Question: {query}\n\nSub-questions (JSON array of strings):"


def build_synthesizer_user_prompt(
    query: str, sub_answers: list[tuple[str, str]], unified_passages: list[dict]
) -> str:
    """Assemble the synthesiser's dynamic message.

    ``sub_answers`` is a list of (sub_question, sub_answer) pairs. We pass
    the unified passage list first so its [Source N] numbering anchors the
    final answer's citations.
    """
    passages_block = build_rag_user_prompt(query, unified_passages)
    sub_blob = "\n\n".join(
        f"[Sub-question {i+1}]: {q}\n{a}" for i, (q, a) in enumerate(sub_answers)
    )
    return (
        f"{passages_block}\n\n---\n\n"
        "PARTIAL ANSWERS (cite only using the unified [Source N] numbering above):\n"
        f"{sub_blob}\n\n"
        "Final synthesised answer:"
    )


# ---------------------------------------------------------------------------
# LLM-as-Judge user-message builders
# ---------------------------------------------------------------------------

def build_judge_faithfulness_prompt(context: str, answer: str) -> str:
    return (
        "Rate how faithfully the ANSWER stays within the CONTEXT on a 1-5 scale.\n"
        "5 = every claim grounded; 1 = hallucinated.\n"
        'Return strict JSON: {"score": <1-5>, "reason": "..."}\n\n'
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )


def build_judge_relevance_prompt(question: str, answer: str) -> str:
    return (
        "Rate how directly the ANSWER addresses the QUESTION on a 1-5 scale.\n"
        '5 = directly answers; 1 = off-topic. Return strict JSON: {"score": <1-5>, "reason": "..."}\n\n'
        f"QUESTION: {question}\nANSWER: {answer}"
    )


def build_judge_hallucination_prompt(context: str, answer: str) -> str:
    return (
        "Identify factual claims in the ANSWER that are NOT supported by the CONTEXT.\n"
        'Return strict JSON: {"severity": "none|minor|major", '
        '"unsupported_claims": ["..."], "reason": "..."}\n\n'
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
