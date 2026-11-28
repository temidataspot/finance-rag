"""Parse a 10-K HTML filing into ordered heading / text / table blocks, tagged with their Item.

Inspect one filing, from the project root:
    python -m ingestion.parse_filing data\\raw\\AAPL\\FY2024_0000320193-24-000123.htm
"""

import re
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from ingestion.table_to_markdown import (
    TableRow,
    convert_table,
    is_data_table,
    normalize_whitespace,
    read_table_rows,
)

# Inline-XBRL filings are XHTML; the lenient HTML parser is deliberate.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

PARSER_VERSION = "html_v1"

CONTAINER_TAG_NAMES = ["div", "p", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6"]
HIDDEN_STYLE_PATTERN = re.compile(r"display:\s*none", re.IGNORECASE)
ITEM_HEADING_PATTERN = re.compile(r"^Item\s+(\d{1,2}[A-C]?)\s*[.:]\s*(.*)$", re.IGNORECASE)
ITEM_REFERENCE_PATTERN = re.compile(r"\bItem\s+\d{1,2}[A-C]?\.", re.IGNORECASE)
PART_HEADING_PATTERN = re.compile(r"^PART\s+(I{1,3}|IV)\b", re.IGNORECASE)
PAGE_NUMBER_PATTERN = re.compile(r"^(Page\s+)?\d{1,3}$", re.IGNORECASE)

MAX_HEADING_LENGTH = 200
MAX_PAGE_FURNITURE_LENGTH = 100
MIN_ITEM_REFERENCES_FOR_TABLE_OF_CONTENTS = 3

# Some filers (e.g. JPMorgan) file the 10-K as a wrapper: Items 7 and 8 only point to pages
# of an Annual Report appended after Item 15. Once past the last Item, these exact headings
# (which also run along the top of each page) map Annual Report content back to its Item.
LAST_ITEM_SECTION_IDS = {"Item 15", "Item 16"}
ANNUAL_REPORT_SECTION_HEADINGS: dict[str, str] = {
    # Start of the appended Annual Report
    "table of contents": "Annual report",
    "financial section": "Annual report",
    # MD&A: short (JPM) and full-length (XOM) titles
    "management's discussion and analysis": "Item 7",
    "management's discussion and analysis of financial condition and results of operations": (
        "Item 7"
    ),
    "management's report on internal control over financial reporting": "Item 9A",
    # Financial statements: plural and singular forms used by different filers
    "report of independent registered public accounting firm": "Item 8",
    "consolidated statements of income": "Item 8",
    "consolidated statement of income": "Item 8",
    "consolidated statements of comprehensive income": "Item 8",
    "consolidated statement of comprehensive income": "Item 8",
    "consolidated balance sheets": "Item 8",
    "consolidated balance sheet": "Item 8",
    "consolidated statements of changes in stockholders' equity": "Item 8",
    "consolidated statement of changes in equity": "Item 8",
    "consolidated statements of cash flows": "Item 8",
    "consolidated statement of cash flows": "Item 8",
    "notes to consolidated financial statements": "Item 8",
    # Back matter
    "glossary of terms and acronyms": "Annual report",
}
DASH_VARIANTS_TO_HYPHEN = str.maketrans(
    {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-"}
)


def normalize_heading_key(text: str) -> str:
    """Lowercase, straight apostrophes, no trailing punctuation, for exact heading matches."""
    return normalize_whitespace(text).lower().replace("\u2019", "'").rstrip(".:")


BlockType = Literal["heading", "text", "table"]


@dataclass(frozen=True)
class ParsedBlock:
    block_index: int
    block_type: BlockType
    section_id: str  # e.g. 'Item 7'; 'Cover' before the first Item heading
    section_title: str
    text: str  # Markdown for tables
    columns_aligned: bool | None = None  # tables only


def remove_hidden_content(filing_soup: BeautifulSoup) -> None:
    """Drop the hidden XBRL header, display:none elements, scripts and styles."""
    hidden_elements = [
        *filing_soup.find_all(["ix:header", "script", "style"]),
        *filing_soup.find_all(style=HIDDEN_STYLE_PATTERN),
    ]
    for hidden_element in hidden_elements:
        if isinstance(hidden_element, Tag) and not hidden_element.decomposed:
            hidden_element.decompose()


def iter_content_elements(container: Tag) -> Iterator[Tag]:
    """Yield the smallest elements that hold content, in document order."""
    for child_element in container.children:
        if not isinstance(child_element, Tag):
            continue
        if child_element.name == "table":
            yield child_element
        elif child_element.find(CONTAINER_TAG_NAMES) is not None:
            yield from iter_content_elements(child_element)
        else:
            yield child_element


def is_table_of_contents(html_table: Tag) -> bool:
    table_text = normalize_whitespace(html_table.get_text(" "))
    item_reference_count = len(ITEM_REFERENCE_PATTERN.findall(table_text))
    return item_reference_count >= MIN_ITEM_REFERENCES_FOR_TABLE_OF_CONTENTS


def is_page_furniture(block_text: str) -> bool:
    """Page numbers and running headers/footers such as 'Apple Inc. | 2024 Form 10-K | 23'."""
    if PAGE_NUMBER_PATTERN.match(block_text):
        return True
    comparable_text = block_text.lower().translate(DASH_VARIANTS_TO_HYPHEN)
    return len(block_text) <= MAX_PAGE_FURNITURE_LENGTH and "form 10-k" in comparable_text


def layout_table_to_text(table_rows: list[TableRow]) -> str:
    """Flatten a non-data table (bullet lists, page footers) to text, dropping page furniture."""
    row_lines = [
        normalize_whitespace(" ".join([table_row.label, *table_row.values]))
        for table_row in table_rows
    ]
    return "\n".join(
        row_line for row_line in row_lines if row_line and not is_page_furniture(row_line)
    )


def parse_filing_html(raw_html: bytes | str) -> list[ParsedBlock]:
    filing_soup = BeautifulSoup(raw_html, "lxml")
    remove_hidden_content(filing_soup)
    document_body = filing_soup.body or filing_soup

    parsed_blocks: list[ParsedBlock] = []
    section_id = "Cover"
    section_title = "Cover page and table of contents"
    reached_end_of_items = False

    def add_block(block_type: BlockType, text: str, columns_aligned: bool | None = None) -> None:
        parsed_blocks.append(
            ParsedBlock(
                block_index=len(parsed_blocks),
                block_type=block_type,
                section_id=section_id,
                section_title=section_title,
                text=text,
                columns_aligned=columns_aligned,
            )
        )

    for content_element in iter_content_elements(document_body):
        if content_element.name == "table":
            if is_table_of_contents(content_element):
                continue
            table_rows = read_table_rows(content_element)
            if not table_rows:
                continue
            if is_data_table(table_rows):
                converted_table = convert_table(table_rows)
                add_block("table", converted_table.to_markdown(), converted_table.columns_aligned)
                continue
            # Layout tables (bullet lists, and some filers' Item headings) are classified as text.
            block_text = layout_table_to_text(table_rows)
        else:
            block_text = normalize_whitespace(content_element.get_text(" "))

        if not block_text or is_page_furniture(block_text):
            continue

        item_heading_match = ITEM_HEADING_PATTERN.match(block_text)
        annual_report_section_id = (
            ANNUAL_REPORT_SECTION_HEADINGS.get(normalize_heading_key(block_text))
            if reached_end_of_items
            else None
        )

        if item_heading_match and len(block_text) <= MAX_HEADING_LENGTH:
            section_id = f"Item {item_heading_match.group(1).upper()}"
            section_title = block_text
            if section_id in LAST_ITEM_SECTION_IDS:
                reached_end_of_items = True
            add_block("heading", block_text)
        elif annual_report_section_id is not None:
            if normalize_heading_key(block_text) == normalize_heading_key(section_title):
                continue  # running page header repeating the current section
            section_id = annual_report_section_id
            section_title = block_text
            add_block("heading", block_text)
        elif PART_HEADING_PATTERN.match(block_text) and len(block_text) <= MAX_HEADING_LENGTH:
            add_block("heading", block_text)
        else:
            add_block("text", block_text)

    return parsed_blocks


def main() -> None:
    filing_path = Path(sys.argv[1])
    parsed_blocks = parse_filing_html(filing_path.read_bytes())

    block_type_counts = Counter(parsed_block.block_type for parsed_block in parsed_blocks)
    table_blocks = [block for block in parsed_blocks if block.block_type == "table"]
    misaligned_table_count = sum(1 for block in table_blocks if not block.columns_aligned)

    print(f"Parser {PARSER_VERSION}: {filing_path}")
    print(f"Blocks: {len(parsed_blocks)}  {dict(block_type_counts)}")
    print(f"Tables: {len(table_blocks)}  ({misaligned_table_count} flagged as not aligned)")

    print("\n=== SECTIONS (block count, title) ===")
    section_block_counts = Counter(
        (parsed_block.section_id, parsed_block.section_title) for parsed_block in parsed_blocks
    )
    for (section_id, section_title), block_count in section_block_counts.items():
        print(f"  {section_id:<9} {block_count:>5}  {section_title[:70]}")

    print("\n=== FIRST TABLE IN ITEM 8 (first 12 lines) ===")
    first_item_8_table = next(
        (block for block in table_blocks if block.section_id == "Item 8"), None
    )
    if first_item_8_table is not None:
        print("\n".join(first_item_8_table.text.splitlines()[:12]))

    print("\n=== FIRST 3 TEXT BLOCKS IN ITEM 7 ===")
    item_7_text_blocks = [
        block
        for block in parsed_blocks
        if block.section_id == "Item 7" and block.block_type == "text"
    ][:3]
    for text_block in item_7_text_blocks:
        print(f"  - {text_block.text[:200]}")


if __name__ == "__main__":
    main()
