from datetime import date

import pytest

from ingestion.edgar_client import CompanyIdentity, EdgarClient, FilingMetadata, _extract_filings


def build_filing_columns(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    """Build EDGAR's column-oriented filing format from a list of row dicts."""
    column_names = ["form", "accessionNumber", "filingDate", "reportDate", "primaryDocument"]
    return {column_name: [row[column_name] for row in rows] for column_name in column_names}


def make_filing_row(form_type: str, report_date: str = "2024-12-31") -> dict[str, str]:
    return {
        "form": form_type,
        "accessionNumber": f"0000000000-25-{abs(hash(form_type)) % 100000:06d}",
        "filingDate": "2025-02-14",
        "reportDate": report_date,
        "primaryDocument": "example-20241231.htm",
    }


def test_extract_filings_keeps_exact_form_type_only():
    filing_columns = build_filing_columns(
        [make_filing_row("10-K"), make_filing_row("10-K/A"), make_filing_row("8-K")]
    )
    extracted_filings = _extract_filings(filing_columns, "10-K")
    assert [filing.form_type for filing in extracted_filings] == ["10-K"]


def test_extract_filings_skips_rows_without_report_date():
    filing_columns = build_filing_columns([make_filing_row("10-K", report_date="")])
    assert _extract_filings(filing_columns, "10-K") == []


def test_fiscal_year_uses_period_end_year_for_january_year_end():
    walmart_style_filing = FilingMetadata(
        accession_number="0000104169-25-000021",
        form_type="10-K",
        filing_date=date(2025, 3, 14),
        report_date=date(2025, 1, 31),
        primary_document="wmt-20250131.htm",
    )
    assert walmart_style_filing.fiscal_year == 2025


class FakeResponse:
    def __init__(self, json_payload: dict):
        self._json_payload = json_payload

    def json(self) -> dict:
        return self._json_payload


FAKE_TICKER_TABLE = {
    "0": {"cik_str": 2115436, "ticker": "XOM", "title": "ExxonMobil Holdings Corp"},
    "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
}


@pytest.fixture
def offline_edgar_client(monkeypatch: pytest.MonkeyPatch) -> EdgarClient:
    edgar_client = EdgarClient(user_agent="test-suite test@example.com")
    monkeypatch.setattr(edgar_client, "_get", lambda url: FakeResponse(FAKE_TICKER_TABLE))
    return edgar_client


def test_cik_override_replaces_ticker_lookup(offline_edgar_client: EdgarClient):
    companies_by_ticker = offline_edgar_client.lookup_companies(
        ["XOM", "AAPL"],
        cik_overrides={"XOM": {"cik": "34088", "company_name": "Exxon Mobil Corp"}},
    )
    assert companies_by_ticker["XOM"] == CompanyIdentity(
        ticker="XOM", cik="0000034088", company_name="Exxon Mobil Corp"
    )
    assert companies_by_ticker["AAPL"].cik == "0000320193"


def test_unknown_ticker_raises_clear_error(offline_edgar_client: EdgarClient):
    with pytest.raises(ValueError, match="NOTREAL"):
        offline_edgar_client.lookup_companies(["AAPL", "NOTREAL"])
