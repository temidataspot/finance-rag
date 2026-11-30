from generation.answer_question import extract_cited_source_numbers, is_refusal


def test_fullwidth_brackets_from_gpt_oss_are_parsed():
    answer_text = "Apple's total net sales were $391,035 million in fiscal 2024【S8】."
    assert extract_cited_source_numbers(answer_text) == [8]


def test_ascii_bracket_forms_are_parsed():
    assert extract_cited_source_numbers("Revenue rose [S2, S5] and costs fell [S1][S4].") == [
        2,
        5,
        1,
        4,
    ]


def test_repeated_citations_are_deduplicated_in_first_seen_order():
    assert extract_cited_source_numbers("A [S3]. B [S1]. C [S3].") == [3, 1]


def test_brackets_without_source_numbers_are_ignored():
    assert extract_cited_source_numbers("Growth was 2% [rounded] [S2].") == [2]


def test_refusal_marker_detected_even_with_markdown_bold():
    assert is_refusal("**INSUFFICIENT_EVIDENCE:** The sources do not cover Tesla.")
    assert not is_refusal("Total net sales were $391,035 million [S1].")
