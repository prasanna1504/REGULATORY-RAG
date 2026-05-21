"""Citation validation: catches the most common hallucination mode where
the model invents a [Source N] that doesn't correspond to a retrieved passage.

Validity rule:
- Every [Source N] appearing in the answer must have 1 <= N <= len(passages).
- We don't try to check *semantic* faithfulness here -- that's the LLM-as-Judge's job.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_CITATION_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)


@dataclass
class CitationReport:
    total_citations: int
    valid_citations: int
    invalid_citations: list[int] = field(default_factory=list)
    uncited_answer: bool = False

    @property
    def validity_rate(self) -> float:
        if self.total_citations == 0:
            return 0.0
        return self.valid_citations / self.total_citations

    @property
    def is_valid(self) -> bool:
        """An answer is 'valid' if every citation points to a real passage
        AND the answer isn't a long uncited prose blob."""
        return not self.invalid_citations and not self.uncited_answer


def validate_citations(
    answer: str,
    passages: list[dict[str, Any]],
    min_words_before_requiring_citation: int = 30,
) -> CitationReport:
    nums = [int(m.group(1)) for m in _CITATION_RE.finditer(answer)]
    n = len(passages)

    invalid = sorted({x for x in nums if not (1 <= x <= n)})
    valid = len(nums) - len(invalid)

    # An answer longer than N words with zero citations is suspicious unless
    # it is a refusal (handled by caller via REFUSAL_MARKER check).
    uncited = not nums and len(answer.split()) > min_words_before_requiring_citation

    return CitationReport(
        total_citations=len(nums),
        valid_citations=valid,
        invalid_citations=invalid,
        uncited_answer=uncited,
    )


def cited_passage_numbers(answer: str) -> set[int]:
    return {int(m.group(1)) for m in _CITATION_RE.finditer(answer)}
