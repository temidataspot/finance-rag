from evals.golden_schema import Evidence, ExpectedValue
from evals.scoring import evidence_is_retrieved, expected_value_is_present, extract_numbers
from retrieval.search import RetrievedChunk


def usd_millions(value: float) -> ExpectedValue:
    return ExpectedValue(
        value=value, unit="usd_millions", absolute_tolerance=50, description="test"
    )


def percent(value: float, tolerance: float = 0.1) -> ExpectedValue:
    return ExpectedValue(
        value=value, unit="percent", absolute_tolerance=tolerance, description="test"
    )


def test_exact_millions_with_comma():
    assert expected_value_is_present(
        usd_millions(391035), "Sales were $391,035 million in fiscal 2024【S8】."
    )


def test_billions_rounded_to_one_decimal_are_accepted():
    assert expected_value_is_present(usd_millions(391035), "Sales were about $391.0 billion.")


def test_wrong_number_is_rejected():
    assert not expected_value_is_present(usd_millions(391035), "Sales were $319,035 million.")


def test_percent_with_space_is_accepted():
    assert expected_value_is_present(percent(2.0), "an increase of about 2 % year-over-year")


def test_percent_is_not_confused_with_plain_number():
    assert not expected_value_is_present(percent(2.0), "Apple has 2 product lines.")


def test_source_and_year_labels_are_not_numbers():
    extracted_values = [number.value for number in extract_numbers("See 【S8】 for FY2024.")]
    assert 8 not in extracted_values and 2024 not in extracted_values


def test_trailing_comma_does_not_break_parsing():
    assert expected_value_is_present(usd_millions(383285), "from $383,285, to $391,035 million")


def make_chunk(company_ticker: str, fiscal_year: int, chunk_text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        company_ticker=company_ticker,
        fiscal_year=fiscal_year,
        section_id="Item 8",
        chunk_type="table",
        chunk_text=chunk_text,
        vector_rank=1,
        keyword_rank=None,
        fused_score=0.03,
    )


def test_evidence_must_come_from_the_right_filing():
    evidence = Evidence(company_ticker="AAPL", fiscal_year=2024, evidence_text="391,035")
    right_filing = [make_chunk("AAPL", 2024, "| Total net sales | $391,035 |")]
    wrong_year = [make_chunk("AAPL", 2025, "| Total net sales | $391,035 |")]
    assert evidence_is_retrieved(evidence, right_filing)
    assert not evidence_is_retrieved(evidence, wrong_year)
