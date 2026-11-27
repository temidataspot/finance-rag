"""Minimal, polite client for SEC EDGAR: ticker lookup, filing lists, document downloads."""

import time
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

TICKER_LOOKUP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_BASE_URL = "https://data.sec.gov/submissions"
ARCHIVES_BASE_URL = "https://www.sec.gov/Archives/edgar/data"

MIN_SECONDS_BETWEEN_REQUESTS = 0.15  # ~6 requests/second; SEC limit is 10
MAX_ATTEMPTS = 4
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class CompanyIdentity:
    ticker: str
    cik: str  # zero-padded to 10 digits, as the submissions API expects
    company_name: str


@dataclass(frozen=True)
class FilingMetadata:
    accession_number: str
    form_type: str
    filing_date: date
    report_date: date  # end of the period the filing covers
    primary_document: str

    @property
    def fiscal_year(self) -> int:
        return self.report_date.year


class EdgarClient:
    def __init__(self, user_agent: str, timeout_seconds: float = 30.0):
        self._http_client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout_seconds,
            follow_redirects=True,
        )
        self._last_request_time = 0.0

    def __enter__(self) -> "EdgarClient":
        return self

    def __exit__(self, *exception_info: object) -> None:
        self._http_client.close()

    def _get(self, url: str) -> httpx.Response:
        """GET with rate limiting and retries on transient failures."""
        for attempt_number in range(1, MAX_ATTEMPTS + 1):
            seconds_since_last_request = time.monotonic() - self._last_request_time
            if seconds_since_last_request < MIN_SECONDS_BETWEEN_REQUESTS:
                time.sleep(MIN_SECONDS_BETWEEN_REQUESTS - seconds_since_last_request)
            self._last_request_time = time.monotonic()

            try:
                response = self._http_client.get(url)
            except httpx.TransportError:
                if attempt_number == MAX_ATTEMPTS:
                    raise
            else:
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    response.raise_for_status()
                    return response
                if attempt_number == MAX_ATTEMPTS:
                    response.raise_for_status()

            time.sleep(2**attempt_number)  # 2s, 4s, 8s

        raise RuntimeError(f"Failed to fetch {url} after {MAX_ATTEMPTS} attempts")

    def lookup_companies(
        self, tickers: list[str], cik_overrides: dict[str, dict[str, str]] | None = None
    ) -> dict[str, CompanyIdentity]:
        """Map tickers to CIKs and official company names.

        cik_overrides pins a ticker to a specific CIK, for tickers that now point to a
        different legal entity than the one that filed the historical reports.
        """
        ticker_table = self._get(TICKER_LOOKUP_URL).json()
        companies_by_ticker = {
            company_entry["ticker"].upper(): CompanyIdentity(
                ticker=company_entry["ticker"].upper(),
                cik=str(company_entry["cik_str"]).zfill(10),
                company_name=company_entry["title"],
            )
            for company_entry in ticker_table.values()
        }

        for overridden_ticker, override_details in (cik_overrides or {}).items():
            companies_by_ticker[overridden_ticker.upper()] = CompanyIdentity(
                ticker=overridden_ticker.upper(),
                cik=override_details["cik"].zfill(10),
                company_name=override_details["company_name"],
            )

        requested_tickers = [ticker.upper() for ticker in tickers]
        unknown_tickers = [
            ticker for ticker in requested_tickers if ticker not in companies_by_ticker
        ]
        if unknown_tickers:
            raise ValueError(f"Tickers not found on EDGAR: {unknown_tickers}")

        return {ticker: companies_by_ticker[ticker] for ticker in requested_tickers}

    def list_filings(
        self, company: CompanyIdentity, form_type: str, earliest_filing_date: date
    ) -> list[FilingMetadata]:
        """All filings of one form type filed on or after earliest_filing_date, newest first."""
        submissions = self._get(f"{SUBMISSIONS_BASE_URL}/CIK{company.cik}.json").json()
        recent_filings_page = submissions["filings"]["recent"]

        matching_filings = _extract_filings(recent_filings_page, form_type)
        oldest_date_seen = _oldest_filing_date(recent_filings_page)

        # Busy filers (e.g. banks) overflow into extra pages of older filings.
        for older_page_reference in submissions["filings"].get("files", []):
            if oldest_date_seen is not None and oldest_date_seen < earliest_filing_date:
                break
            older_filings_page = self._get(
                f"{SUBMISSIONS_BASE_URL}/{older_page_reference['name']}"
            ).json()
            matching_filings.extend(_extract_filings(older_filings_page, form_type))
            oldest_date_seen = _oldest_filing_date(older_filings_page)

        return [filing for filing in matching_filings if filing.filing_date >= earliest_filing_date]

    def build_document_url(self, company: CompanyIdentity, filing: FilingMetadata) -> str:
        accession_folder = filing.accession_number.replace("-", "")
        cik_without_padding = str(int(company.cik))
        return (
            f"{ARCHIVES_BASE_URL}/{cik_without_padding}/{accession_folder}/"
            f"{filing.primary_document}"
        )

    def download_document(self, company: CompanyIdentity, filing: FilingMetadata) -> bytes:
        return self._get(self.build_document_url(company, filing)).content


def _extract_filings(filing_columns: dict[str, Any], form_type: str) -> list[FilingMetadata]:
    """EDGAR returns filings as parallel columns; turn matching rows into objects."""
    extracted_filings = []
    for row_index, row_form_type in enumerate(filing_columns["form"]):
        if row_form_type != form_type:  # exact match, so amendments like '10-K/A' are skipped
            continue
        report_date_text = filing_columns["reportDate"][row_index]
        if not report_date_text:
            continue
        extracted_filings.append(
            FilingMetadata(
                accession_number=filing_columns["accessionNumber"][row_index],
                form_type=row_form_type,
                filing_date=date.fromisoformat(filing_columns["filingDate"][row_index]),
                report_date=date.fromisoformat(report_date_text),
                primary_document=filing_columns["primaryDocument"][row_index],
            )
        )
    return extracted_filings


def _oldest_filing_date(filing_columns: dict[str, Any]) -> date | None:
    filing_dates = filing_columns.get("filingDate", [])
    if not filing_dates:
        return None
    return min(date.fromisoformat(filing_date_text) for filing_date_text in filing_dates)
