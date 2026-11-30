"""Find exact text in parsed filings, to write golden questions and their evidence snippets.

Run from the project root:
    python -m evals.find_evidence "Total net sales" --company AAPL --year 2024
    python -m evals.find_evidence "effective tax rate" --company JPM --year 2025 --section "Item 8"
"""

import argparse
import json

from ingestion.parse_all_filings import PROCESSED_FILINGS_DIRECTORY
from ingestion.parse_filing import PARSER_VERSION
from ingestion.table_to_markdown import normalize_whitespace

TEXT_CONTEXT_CHARACTERS = 200


def describe_table_match(table_markdown: str, lowercase_search_text: str) -> list[str]:
    table_lines = table_markdown.splitlines()
    caption_lines = [line for line in table_lines if line and not line.startswith("|")][:1]
    header_lines = [line for line in table_lines if line.startswith("|")][:1]
    matching_rows = [
        line
        for line in table_lines
        if line.startswith("|") and lowercase_search_text in line.lower()
    ]
    return [*caption_lines, *header_lines, *matching_rows]


def describe_text_match(block_text: str, lowercase_search_text: str) -> str:
    normalized_text = normalize_whitespace(block_text)
    match_position = normalized_text.lower().find(lowercase_search_text)
    snippet_start = max(0, match_position - TEXT_CONTEXT_CHARACTERS)
    snippet_end = match_position + len(lowercase_search_text) + TEXT_CONTEXT_CHARACTERS
    return "..." + normalized_text[snippet_start:snippet_end] + "..."


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("search_text")
    argument_parser.add_argument("--company", required=True)
    argument_parser.add_argument("--year", action="append", type=int, default=[])
    argument_parser.add_argument("--section")
    argument_parser.add_argument("--max-results", type=int, default=8)
    argument_parser.add_argument("--tables-only", action="store_true")
    arguments = argument_parser.parse_args()

    lowercase_search_text = normalize_whitespace(arguments.search_text).lower()
    company_directory = PROCESSED_FILINGS_DIRECTORY / arguments.company.upper()
    shown_result_count = 0

    for processed_path in sorted(company_directory.glob(f"FY*_*.{PARSER_VERSION}.json")):
        fiscal_year = int(processed_path.name[2:6])
        if arguments.year and fiscal_year not in arguments.year:
            continue
        block_dicts = json.loads(processed_path.read_text(encoding="utf-8"))["blocks"]

        for block in block_dicts:
            if arguments.tables_only and block["block_type"] != "table":
                continue
            if arguments.section and block["section_id"] != arguments.section:
                continue
            if lowercase_search_text not in normalize_whitespace(block["text"]).lower():
                continue

            print(
                f"\n=== {arguments.company.upper()} FY{fiscal_year}  "
                f"block #{block['block_index']}  "
                f"{block['section_id']}  [{block['block_type']}]"
            )
            if block["block_type"] == "table":
                for table_line in describe_table_match(block["text"], lowercase_search_text):
                    print(f"  {table_line[:200]}")
                if block.get("columns_aligned") is False:
                    print("  (!) table flagged: column positions may be inaccurate")
            else:
                print(f"  {describe_text_match(block['text'], lowercase_search_text)}")

            shown_result_count += 1
            if shown_result_count >= arguments.max_results:
                print(f"\n(stopped at {arguments.max_results} results; use --max-results for more)")
                return

    if shown_result_count == 0:
        print("No matches.")


if __name__ == "__main__":
    main()
