from src.generation.citation_validator import cited_passage_numbers, validate_citations


PASSAGES = [
    {"chunk_id": f"doc_{i:04d}", "text": f"Passage {i}", "metadata": {}}
    for i in range(3)
]  # 3 passages, so valid citations are [Source 1|2|3]


def test_all_valid_citations():
    answer = "The rule applies to NBFCs [Source 1]. It overrides [Source 2]."
    report = validate_citations(answer, PASSAGES)
    assert report.total_citations == 2
    assert report.valid_citations == 2
    assert report.invalid_citations == []
    assert report.is_valid


def test_invalid_citation_out_of_range():
    answer = "The rule applies [Source 7]."
    report = validate_citations(answer, PASSAGES)
    assert 7 in report.invalid_citations
    assert not report.is_valid


def test_uncited_long_answer_flagged():
    answer = " ".join(["word"] * 40)
    report = validate_citations(answer, PASSAGES, min_words_before_requiring_citation=30)
    assert report.uncited_answer
    assert not report.is_valid


def test_short_answer_without_citations_is_ok():
    answer = "Insufficient information."
    report = validate_citations(answer, PASSAGES, min_words_before_requiring_citation=30)
    assert not report.uncited_answer


def test_cited_passage_numbers_extracts_unique_ids():
    answer = "[Source 1] and [Source 1] and [Source 3]"
    assert cited_passage_numbers(answer) == {1, 3}
