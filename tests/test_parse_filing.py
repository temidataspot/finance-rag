from ingestion.parse_filing import parse_filing_html


def find_block_containing(parsed_blocks, search_text):
    return next(block for block in parsed_blocks if search_text in block.text)


def test_item_heading_inside_layout_table_sets_section():
    filing_html = """
    <html><body>
      <div>Cover page text</div>
      <table><tr><td>Item 7.</td><td>Management’s Discussion and Analysis</td></tr></table>
      <div>Revenue grew strongly this year.</div>
    </body></html>
    """
    parsed_blocks = parse_filing_html(filing_html)
    assert find_block_containing(parsed_blocks, "Revenue grew").section_id == "Item 7"


def test_wrapper_filing_maps_annual_report_headings_to_items():
    filing_html = """
    <html><body>
      <div>Item 7. Management’s Discussion and Analysis.</div>
      <div>Appears on pages 46–160.</div>
      <div>Item 15. Exhibits, Financial Statement Schedules.</div>
      <div>Management’s discussion and analysis</div>
      <div>Net revenue was $182.4 billion.</div>
      <div>Notes to consolidated financial statements</div>
      <div>Note 1 – Basis of presentation.</div>
    </body></html>
    """
    parsed_blocks = parse_filing_html(filing_html)
    assert find_block_containing(parsed_blocks, "Net revenue").section_id == "Item 7"
    assert find_block_containing(parsed_blocks, "Basis of presentation").section_id == "Item 8"


def test_page_footer_in_layout_table_is_dropped():
    filing_html = """
    <html><body>
      <div>Item 1. Business</div>
      <table><tr><td>JPMorgan Chase &amp; Co./2025 Form 10-K</td><td>43</td></tr></table>
      <div>We are a financial services firm.</div>
    </body></html>
    """
    parsed_blocks = parse_filing_html(filing_html)
    assert not any("Form 10-K" in block.text for block in parsed_blocks)


FULL_LENGTH_MDNA_TITLE = (
    "MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS"
)


def test_full_length_mdna_title_in_financial_section_maps_to_item_7():
    filing_html = f"""
    <html><body>
      <div>ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS</div>
      <div>Reference is made to the Financial Section.</div>
      <div>ITEM 15. EXHIBIT AND FINANCIAL STATEMENT SCHEDULES</div>
      <div>FINANCIAL SECTION</div>
      <div>BUSINESS PROFILE</div>
      <div>{FULL_LENGTH_MDNA_TITLE}</div>
      <div>Upstream earnings were $25.4 billion.</div>
      <div>CONSOLIDATED BALANCE SHEET</div>
      <div>Total assets were $453 billion.</div>
    </body></html>
    """
    parsed_blocks = parse_filing_html(filing_html)
    assert find_block_containing(parsed_blocks, "BUSINESS PROFILE").section_id == "Annual report"
    assert find_block_containing(parsed_blocks, "Upstream earnings").section_id == "Item 7"
    assert find_block_containing(parsed_blocks, "Total assets").section_id == "Item 8"
