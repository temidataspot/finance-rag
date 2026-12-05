"""Code-based scoring: numbers in answers and evidence in retrieved chunks. No LLM needed."""

import re
from dataclasses import dataclass

from evals.golden_schema import Evidence, ExpectedValue
from ingestion.table_to_markdown import normalize_whitespace
from retrieval.search import RetrievedChunk

# A number not glued to a preceding letter/dot (so 'S8' and 'FY2024' are skipped),
# optionally followed by a unit word.
NUMBER_WITH_SUFFIX_PATTERN = re.compile(
    r"(?<![\w.])(?P<digits>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<suffix>%|percent\b|trillion\b|billion\b|bn\b|million\b|mn\b)?",
    re.IGNORECASE,
)
SCALE_TO_MILLIONS = {"million": 1.0, "mn": 1.0, "billion": 1_000.0, "bn": 1_000.0, "trillion": 1e6}
SCALE_TO_UNITS = {"million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12}
PERCENT_SUFFIXES = {"%", "percent"}


@dataclass(frozen=True)
class ExtractedNumber:
    value: float
    suffix: str | None  # '%', 'percent', 'million', 'billion', ... or None


def extract_numbers(answer_text: str) -> list[ExtractedNumber]:
    extracted_numbers: list[ExtractedNumber] = []
    for number_match in NUMBER_WITH_SUFFIX_PATTERN.finditer(answer_text):
        digits_text = number_match.group("digits").rstrip(",")
        try:
            number_value = float(digits_text.replace(",", ""))
        except ValueError:
            continue
        suffix_text = number_match.group("suffix")
        extracted_numbers.append(
            ExtractedNumber(value=number_value, suffix=suffix_text.lower() if suffix_text else None)
        )
    return extracted_numbers


def convert_to_unit(extracted_number: ExtractedNumber, unit: str) -> float | None:
    """Express an extracted number in the expected unit, or None if it can't be that unit."""
    is_percent = extracted_number.suffix in PERCENT_SUFFIXES
    if unit == "percent":
        return extracted_number.value if is_percent else None
    if is_percent:
        return None
    if unit == "usd_millions":
        # No scale word: filings report in millions, so read it as millions.
        return extracted_number.value * SCALE_TO_MILLIONS.get(extracted_number.suffix or "", 1.0)
    if unit == "usd":
        return extracted_number.value * SCALE_TO_UNITS.get(extracted_number.suffix or "", 1.0)
    return extracted_number.value  # count, ratio


def expected_value_is_present(expected_value: ExpectedValue, answer_text: str) -> bool:
    """Signs are ignored: parentheses in answers are usually formula brackets, not negatives."""
    for extracted_number in extract_numbers(answer_text):
        converted_value = convert_to_unit(extracted_number, expected_value.unit)
        if converted_value is None:
            continue
        if (
            abs(abs(converted_value) - abs(expected_value.value))
            <= expected_value.absolute_tolerance + 1e-9
        ):
            return True
    return False


def evidence_is_retrieved(evidence: Evidence, retrieved_chunks: list[RetrievedChunk]) -> bool:
    """Evidence counts as retrieved if a chunk from the right filing contains its text."""
    normalized_evidence_text = normalize_whitespace(evidence.evidence_text)
    return any(
        retrieved_chunk.company_ticker == evidence.company_ticker.upper()
        and retrieved_chunk.fiscal_year == evidence.fiscal_year
        and (evidence.section_id is None or retrieved_chunk.section_id == evidence.section_id)
        and normalized_evidence_text in normalize_whitespace(retrieved_chunk.chunk_text)
        for retrieved_chunk in retrieved_chunks
    )
