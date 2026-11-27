"""Download selected 10-K filings to data/raw and record them in the document registry.

Idempotent: re-running skips filings that are already downloaded and unchanged.

Run from the project root:
    python -m ingestion.download_filings
"""

import hashlib
import logging
from collections import Counter
from pathlib import Path

import psycopg

from core.database import get_db_connection
from core.settings import get_settings
from ingestion.edgar_client import EdgarClient
from ingestion.select_filings import SelectedFiling, load_filing_targets, select_target_filings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FILINGS_DIRECTORY = PROJECT_ROOT / "data" / "raw"

logger = logging.getLogger(__name__)


def build_raw_file_path(selected_filing: SelectedFiling) -> Path:
    company = selected_filing.company
    filing = selected_filing.filing
    file_extension = Path(filing.primary_document).suffix or ".htm"
    file_name = f"FY{filing.fiscal_year}_{filing.accession_number}{file_extension}"
    return RAW_FILINGS_DIRECTORY / company.ticker / file_name


def sha256_of_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_file_atomically(target_path: Path, content: bytes) -> None:
    """Write to a temporary file, then rename, so a crash never leaves a half-written file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    partial_file_path = target_path.with_suffix(target_path.suffix + ".partial")
    partial_file_path.write_bytes(content)
    partial_file_path.replace(target_path)


def ingest_filing(
    edgar_client: EdgarClient, db_connection: psycopg.Connection, selected_filing: SelectedFiling
) -> str:
    """Download and register one filing. Returns 'new', 'unchanged', 'restored' or 'changed'."""
    company = selected_filing.company
    filing = selected_filing.filing
    raw_file_path = build_raw_file_path(selected_filing)
    stored_relative_path = raw_file_path.relative_to(PROJECT_ROOT).as_posix()

    # 1. Short read: what does the registry already know about this filing?
    with db_connection.transaction():
        registry_row = db_connection.execute(
            "SELECT document_id, content_sha256 FROM documents WHERE accession_number = %s",
            (filing.accession_number,),
        ).fetchone()

    if registry_row is not None and raw_file_path.exists():
        if sha256_of_bytes(raw_file_path.read_bytes()) == registry_row[1]:
            return "unchanged"

    # 2. Download outside any transaction (network calls can be slow).
    document_content = edgar_client.download_document(company, filing)
    content_hash = sha256_of_bytes(document_content)
    write_file_atomically(raw_file_path, document_content)

    # 3. Short write.
    with db_connection.transaction():
        if registry_row is None:
            db_connection.execute(
                """
                INSERT INTO documents (
                    company_ticker, company_name, cik, form_type, fiscal_year, filing_date,
                    accession_number, source_url, raw_file_path, content_sha256
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    company.ticker,
                    company.company_name,
                    company.cik,
                    filing.form_type,
                    filing.fiscal_year,
                    filing.filing_date,
                    filing.accession_number,
                    edgar_client.build_document_url(company, filing),
                    stored_relative_path,
                    content_hash,
                ),
            )
            return "new"

        document_id, previous_hash = registry_row
        if content_hash == previous_hash:
            return "restored"

        # Content changed upstream: old chunks are stale, so remove them for re-indexing.
        db_connection.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
        db_connection.execute(
            """
            UPDATE documents
            SET content_sha256 = %s, raw_file_path = %s, ingested_at = now()
            WHERE document_id = %s
            """,
            (content_hash, stored_relative_path, document_id),
        )
        return "changed"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    filing_targets = load_filing_targets()
    outcome_counts: Counter[str] = Counter()

    with EdgarClient(user_agent=settings.edgar_user_agent) as edgar_client:
        selected_filings, missing_targets = select_target_filings(edgar_client, filing_targets)
        if missing_targets:
            logger.warning("No filing found for: %s", ", ".join(missing_targets))

        with get_db_connection() as db_connection:
            for selected_filing in selected_filings:
                filing_label = (
                    f"{selected_filing.company.ticker} FY{selected_filing.filing.fiscal_year}"
                )
                try:
                    outcome = ingest_filing(edgar_client, db_connection, selected_filing)
                except Exception:
                    logger.exception("Failed: %s", filing_label)
                    outcome = "failed"
                outcome_counts[outcome] += 1
                logger.info("%-12s %s", filing_label, outcome)

    logger.info("Done: %s", dict(outcome_counts))
    if outcome_counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
