"""Parse every registered filing into blocks, save as JSON in data/processed, report quality.

Skips filings already parsed with the same PARSER_VERSION from the same source file hash.

Run from the project root:
    python -m ingestion.parse_all_filings
"""

import json
import logging
from dataclasses import asdict
from pathlib import Path

from core.database import get_db_connection
from ingestion.download_filings import write_file_atomically
from ingestion.parse_filing import PARSER_VERSION, parse_filing_html

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_FILINGS_DIRECTORY = PROJECT_ROOT / "data" / "processed"

logger = logging.getLogger(__name__)


def build_processed_file_path(company_ticker: str, fiscal_year: int, accession_number: str) -> Path:
    file_name = f"FY{fiscal_year}_{accession_number}.{PARSER_VERSION}.json"
    return PROCESSED_FILINGS_DIRECTORY / company_ticker / file_name


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with get_db_connection() as db_connection:
        registered_documents = db_connection.execute(
            """
            SELECT document_id, company_ticker, fiscal_year, accession_number,
                   raw_file_path, content_sha256
            FROM documents
            ORDER BY company_ticker, fiscal_year
            """
        ).fetchall()

    total_table_count = 0
    total_flagged_table_count = 0
    print(
        f"\n{'Filing':<12} {'Blocks':>7} {'Tables':>7} {'Flagged':>8} {'Flagged %':>10} "
        f"{'Item 7':>7} {'Item 8':>7}  Outcome"
    )

    for (
        document_id,
        company_ticker,
        fiscal_year,
        accession_number,
        raw_file_path,
        content_sha256,
    ) in registered_documents:
        processed_file_path = build_processed_file_path(
            company_ticker, fiscal_year, accession_number
        )

        cached_output = None
        if processed_file_path.exists():
            cached_output = json.loads(processed_file_path.read_text(encoding="utf-8"))
            if cached_output.get("content_sha256") != content_sha256:
                cached_output = None

        if cached_output is not None:
            block_dicts = cached_output["blocks"]
            outcome = "cached"
        else:
            parsed_blocks = parse_filing_html((PROJECT_ROOT / raw_file_path).read_bytes())
            block_dicts = [asdict(parsed_block) for parsed_block in parsed_blocks]
            parsed_output = {
                "parser_version": PARSER_VERSION,
                "document_id": document_id,
                "accession_number": accession_number,
                "content_sha256": content_sha256,
                "blocks": block_dicts,
            }
            write_file_atomically(
                processed_file_path,
                json.dumps(parsed_output, ensure_ascii=False, indent=1).encode("utf-8"),
            )
            outcome = "parsed"

        table_blocks = [block for block in block_dicts if block["block_type"] == "table"]
        flagged_table_count = sum(1 for block in table_blocks if not block["columns_aligned"])
        flagged_percentage = 100 * flagged_table_count / len(table_blocks) if table_blocks else 0.0
        total_table_count += len(table_blocks)
        total_flagged_table_count += flagged_table_count

        item_7_block_count = sum(1 for block in block_dicts if block["section_id"] == "Item 7")
        item_8_block_count = sum(1 for block in block_dicts if block["section_id"] == "Item 8")

        filing_label = f"{company_ticker} FY{fiscal_year}"
        print(
            f"{filing_label:<12} {len(block_dicts):>7} {len(table_blocks):>7} "
            f"{flagged_table_count:>8} {flagged_percentage:>9.1f}% "
            f"{item_7_block_count:>7} {item_8_block_count:>7}  {outcome}"
        )

    overall_flagged_percentage = (
        100 * total_flagged_table_count / total_table_count if total_table_count else 0.0
    )
    print(
        f"\nTOTAL: {total_table_count} tables, {total_flagged_table_count} flagged "
        f"({overall_flagged_percentage:.1f}%) — parser {PARSER_VERSION}"
    )


if __name__ == "__main__":
    main()
