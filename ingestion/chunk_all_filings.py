"""Chunk every parsed filing with each chunker, store chunks in Postgres, report quality.

Keeps existing chunks for a (document, chunker_version) unless --rebuild is given
(use it after changing a chunker or the parser).

Run from the project root:
    python -m ingestion.chunk_all_filings
    python -m ingestion.chunk_all_filings --rebuild
"""

import argparse
import json
import logging
from collections import Counter
from statistics import mean

from core.database import get_db_connection
from ingestion.chunkers import (
    FIXED_V1,
    LAYOUT_V1,
    BlockDict,
    Chunk,
    DocumentContext,
    chunk_fixed_v1,
    chunk_layout_v1,
)
from ingestion.parse_all_filings import build_processed_file_path

CHUNKER_VERSIONS = (FIXED_V1, LAYOUT_V1)

INSERT_CHUNK_SQL = """
    INSERT INTO chunks (
        document_id, chunker_version, chunk_index, chunk_type, section_id, section_title,
        chunk_text, token_count, source_block_start, source_block_end
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

logger = logging.getLogger(__name__)


def build_chunks(
    chunker_version: str, block_dicts: list[BlockDict], document_context: DocumentContext
) -> list[Chunk]:
    if chunker_version == FIXED_V1:
        return chunk_fixed_v1(block_dicts)
    return chunk_layout_v1(block_dicts, document_context)


def count_chunks_mixing_items(chunks: list[Chunk], block_dicts: list[BlockDict]) -> int:
    section_by_block_index = {block["block_index"]: block["section_id"] for block in block_dicts}
    return sum(
        1
        for chunk in chunks
        if len(
            {
                section_by_block_index[block_index]
                for block_index in range(chunk.source_block_start, chunk.source_block_end + 1)
                if block_index in section_by_block_index
            }
        )
        > 1
    )


def count_tables_spanning_chunks(
    chunks: list[Chunk], block_dicts: list[BlockDict]
) -> tuple[int, int]:
    """Return (tables appearing in more than one chunk, total tables)."""
    table_block_indexes = {
        block["block_index"] for block in block_dicts if block["block_type"] == "table"
    }
    chunk_count_per_table: Counter[int] = Counter()
    for chunk in chunks:
        for block_index in range(chunk.source_block_start, chunk.source_block_end + 1):
            if block_index in table_block_indexes:
                chunk_count_per_table[block_index] += 1
    spanning_table_count = sum(
        1 for chunk_count in chunk_count_per_table.values() if chunk_count > 1
    )
    return spanning_table_count, len(table_block_indexes)


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="replace existing chunks (after chunker/parser changes)",
    )
    arguments = argument_parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    token_counts_by_version: dict[str, list[int]] = {version: [] for version in CHUNKER_VERSIONS}
    totals_by_version: dict[str, Counter[str]] = {
        version: Counter() for version in CHUNKER_VERSIONS
    }

    with get_db_connection() as db_connection:
        registered_documents = db_connection.execute(
            """
            SELECT document_id, company_ticker, company_name, fiscal_year, form_type,
                accession_number
            FROM documents
            ORDER BY company_ticker, fiscal_year
            """
        ).fetchall()

        for (
            document_id,
            company_ticker,
            company_name,
            fiscal_year,
            form_type,
            accession_number,
        ) in registered_documents:
            processed_file_path = build_processed_file_path(
                company_ticker, fiscal_year, accession_number
            )
            if not processed_file_path.exists():
                logger.warning(
                    "Not parsed yet: %s FY%s (run parse_all_filings first)",
                    company_ticker,
                    fiscal_year,
                )
                continue

            block_dicts = json.loads(processed_file_path.read_text(encoding="utf-8"))["blocks"]
            document_context = DocumentContext(
                company_name=company_name, fiscal_year=fiscal_year, form_type=form_type
            )

            for chunker_version in CHUNKER_VERSIONS:
                chunks = build_chunks(chunker_version, block_dicts, document_context)

                with db_connection.transaction():
                    existing_count_row = db_connection.execute(
                        "SELECT count(*) FROM chunks "
                        "WHERE document_id = %s AND chunker_version = %s",
                        (document_id, chunker_version),
                    ).fetchone()
                    existing_chunk_count = existing_count_row[0] if existing_count_row else 0

                    if existing_chunk_count and not arguments.rebuild:
                        outcome = "kept"
                    else:
                        db_connection.execute(
                            "DELETE FROM chunks WHERE document_id = %s AND chunker_version = %s",
                            (document_id, chunker_version),
                        )
                        with db_connection.cursor() as db_cursor:
                            db_cursor.executemany(
                                INSERT_CHUNK_SQL,
                                [
                                    (
                                        document_id,
                                        chunker_version,
                                        chunk.chunk_index,
                                        chunk.chunk_type,
                                        chunk.section_id,
                                        chunk.section_title,
                                        chunk.chunk_text,
                                        chunk.token_count,
                                        chunk.source_block_start,
                                        chunk.source_block_end,
                                    )
                                    for chunk in chunks
                                ],
                            )
                        outcome = "written"

                logger.info(
                    "%-6s FY%s  %-9s  %5d chunks  %s",
                    company_ticker,
                    fiscal_year,
                    chunker_version,
                    len(chunks),
                    outcome,
                )

                spanning_table_count, total_table_count = count_tables_spanning_chunks(
                    chunks, block_dicts
                )
                token_counts_by_version[chunker_version].extend(
                    chunk.token_count for chunk in chunks
                )
                version_totals = totals_by_version[chunker_version]
                version_totals["chunks"] += len(chunks)
                version_totals["table_chunks"] += sum(
                    1 for chunk in chunks if chunk.chunk_type == "table"
                )
                version_totals["mixing_items"] += count_chunks_mixing_items(chunks, block_dicts)
                version_totals["spanning_tables"] += spanning_table_count
                version_totals["tables"] += total_table_count

    print(
        f"\n{'Chunker':<10} {'Chunks':>7} {'Mean tok':>9} {'Max tok':>8} {'Table chunks':>13} "
        f"{'Mixing Items':>14} {'Tables split':>14}"
    )
    for chunker_version in CHUNKER_VERSIONS:
        version_totals = totals_by_version[chunker_version]
        token_counts = token_counts_by_version[chunker_version]
        mixing_percentage = 100 * version_totals["mixing_items"] / max(1, version_totals["chunks"])
        spanning_percentage = (
            100 * version_totals["spanning_tables"] / max(1, version_totals["tables"])
        )
        print(
            f"{chunker_version:<10} {version_totals['chunks']:>7} {mean(token_counts):>9.0f} "
            f"{max(token_counts):>8} {version_totals['table_chunks']:>13} "
            f"{version_totals['mixing_items']:>6} ({mixing_percentage:4.1f}%) "
            f"{version_totals['spanning_tables']:>6} ({spanning_percentage:4.1f}%)"
        )


if __name__ == "__main__":
    main()
