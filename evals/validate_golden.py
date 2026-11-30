"""Validate a golden question file: schema, unique ids, and that every evidence snippet exists.

Run from the project root:
    python -m evals.validate_golden
    python -m evals.validate_golden evals/golden/v1.jsonl
"""

import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from evals.golden_schema import Evidence, GoldenQuestion, load_golden_questions
from ingestion.parse_all_filings import PROCESSED_FILINGS_DIRECTORY
from ingestion.parse_filing import PARSER_VERSION
from ingestion.table_to_markdown import normalize_whitespace

DEFAULT_GOLDEN_PATH = Path("evals/golden/v1.jsonl")


@lru_cache
def load_filing_text_by_section(company_ticker: str, fiscal_year: int) -> dict[str, str] | None:
    """All block text of one parsed filing, whitespace-normalised and grouped by section."""
    company_directory = PROCESSED_FILINGS_DIRECTORY / company_ticker
    matching_paths = list(company_directory.glob(f"FY{fiscal_year}_*.{PARSER_VERSION}.json"))
    if not matching_paths:
        return None

    block_dicts = json.loads(matching_paths[0].read_text(encoding="utf-8"))["blocks"]
    section_texts: dict[str, list[str]] = {}
    for block in block_dicts:
        section_texts.setdefault(block["section_id"], []).append(
            normalize_whitespace(block["text"])
        )
    return {section_id: " ".join(texts) for section_id, texts in section_texts.items()}


def evidence_is_present(evidence: Evidence) -> bool | None:
    """True/False, or None if the filing itself is not available."""
    text_by_section = load_filing_text_by_section(
        evidence.company_ticker.upper(), evidence.fiscal_year
    )
    if text_by_section is None:
        return None
    normalized_evidence = normalize_whitespace(evidence.evidence_text)
    searchable_section_ids = [evidence.section_id] if evidence.section_id else list(text_by_section)
    return any(
        normalized_evidence in text_by_section.get(section_id, "")
        for section_id in searchable_section_ids
    )


def other_fiscal_years_containing(evidence: Evidence) -> list[int]:
    company_directory = PROCESSED_FILINGS_DIRECTORY / evidence.company_ticker.upper()
    available_years = sorted(
        {int(processed_path.name[2:6]) for processed_path in company_directory.glob("FY*.json")}
    )
    return [
        fiscal_year
        for fiscal_year in available_years
        if fiscal_year != evidence.fiscal_year
        and evidence_is_present(evidence.model_copy(update={"fiscal_year": fiscal_year}))
    ]


def find_problems(golden_questions: list[GoldenQuestion]) -> list[str]:
    problems: list[str] = []

    question_id_counts = Counter(
        golden_question.question_id for golden_question in golden_questions
    )
    problems.extend(
        f"duplicate question_id {question_id}"
        for question_id, occurrence_count in question_id_counts.items()
        if occurrence_count > 1
    )

    for golden_question in golden_questions:
        if "TODO" in golden_question.expected_answer:
            problems.append(f"{golden_question.question_id}: expected_answer is still TODO")
        for evidence in golden_question.evidence:
            evidence_label = (
                f"{golden_question.question_id}: {evidence.evidence_text!r} "
                f"in {evidence.company_ticker} FY{evidence.fiscal_year}"
            )
            presence = evidence_is_present(evidence)
            if presence is None:
                problems.append(f"{evidence_label}: filing not found in data/processed")
            elif not presence:
                found_in_years = other_fiscal_years_containing(evidence)
                hint = (
                    " (but found in " + ", ".join(f"FY{year}" for year in found_in_years) + ")"
                    if found_in_years
                    else ""
                )
                problems.append(f"{evidence_label}: NOT FOUND{hint}")

            if golden_question.company_tickers and (
                evidence.company_ticker not in golden_question.company_tickers
            ):
                problems.append(f"{evidence_label}: company is outside the question's filters")
            if golden_question.fiscal_years and (
                evidence.fiscal_year not in golden_question.fiscal_years
            ):
                problems.append(f"{evidence_label}: fiscal year is outside the question's filters")

    return problems


def main() -> None:
    golden_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_GOLDEN_PATH
    golden_questions = load_golden_questions(golden_path)  # schema errors raise with line numbers

    print(f"{golden_path}: {len(golden_questions)} questions\n")
    print("By type:")
    for question_type, type_count in sorted(
        Counter(golden_question.question_type for golden_question in golden_questions).items()
    ):
        print(f"  {question_type:<15} {type_count:>4}")
    print("By author:")
    for author, author_count in sorted(
        Counter(golden_question.author for golden_question in golden_questions).items()
    ):
        print(f"  {author:<27} {author_count:>4}")

    problems = find_problems(golden_questions)
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  ✗ {problem}")
        raise SystemExit(1)
    print("\n✓ All questions valid; every evidence snippet found in its filing.")


if __name__ == "__main__":
    main()
