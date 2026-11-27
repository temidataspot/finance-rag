"""Pick which 10-K filings to ingest, based on filing_targets.toml.

Dry run (downloads nothing), from the project root:
    python -m ingestion.select_filings
"""

import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from core.settings import get_settings
from ingestion.edgar_client import CompanyIdentity, EdgarClient, FilingMetadata

FILING_TARGETS_PATH = Path(__file__).parent / "filing_targets.toml"


@dataclass(frozen=True)
class SelectedFiling:
    company: CompanyIdentity
    filing: FilingMetadata


def load_filing_targets(targets_path: Path = FILING_TARGETS_PATH) -> dict[str, Any]:
    return tomllib.loads(targets_path.read_text(encoding="utf-8"))


def select_target_filings(
    edgar_client: EdgarClient, filing_targets: dict[str, Any]
) -> tuple[list[SelectedFiling], list[str]]:
    """Return (filings found, targets with no matching filing)."""
    wanted_fiscal_years = set(filing_targets["fiscal_years"])
    # A filing for fiscal year N is always filed in year N or N+1.
    earliest_filing_date = date(min(wanted_fiscal_years), 1, 1)
    companies_by_ticker = edgar_client.lookup_companies(
        filing_targets["companies"], cik_overrides=filing_targets.get("cik_overrides", {})
    )

    selected_filings: list[SelectedFiling] = []
    missing_targets: list[str] = []

    for ticker, company in companies_by_ticker.items():
        company_filings = edgar_client.list_filings(
            company, filing_targets["form_type"], earliest_filing_date
        )

        filings_by_fiscal_year: dict[int, FilingMetadata] = {}
        for filing in company_filings:  # newest first, so the first one per year wins
            if filing.fiscal_year in wanted_fiscal_years:
                filings_by_fiscal_year.setdefault(filing.fiscal_year, filing)

        for fiscal_year in sorted(wanted_fiscal_years):
            if fiscal_year in filings_by_fiscal_year:
                selected_filings.append(
                    SelectedFiling(company, filings_by_fiscal_year[fiscal_year])
                )
            else:
                missing_targets.append(f"{ticker} FY{fiscal_year}")

    return selected_filings, missing_targets


def main() -> None:
    settings = get_settings()
    filing_targets = load_filing_targets()

    with EdgarClient(user_agent=settings.edgar_user_agent) as edgar_client:
        selected_filings, missing_targets = select_target_filings(edgar_client, filing_targets)

    for selected_filing in selected_filings:
        company = selected_filing.company
        filing = selected_filing.filing
        print(
            f"{company.ticker:<6} FY{filing.fiscal_year}  "
            f"period end {filing.report_date}  filed {filing.filing_date}  "
            f"{filing.accession_number}  {filing.primary_document}"
        )

    print(f"\nSelected: {len(selected_filings)} filings")
    if missing_targets:
        print(f"Missing:  {', '.join(missing_targets)}")


if __name__ == "__main__":
    main()
