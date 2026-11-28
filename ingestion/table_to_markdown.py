"""Convert an HTML table from an SEC filing into Markdown, keeping each value under its column.

Filings split one visible cell across several HTML cells ('$' | '1,234' | ')'), and use colspan
inconsistently between header and body rows. So values are aligned to headers by ORDER after
merging split cells, not by grid position, and any table where that can't be confirmed is
flagged with columns_aligned=False instead of guessed.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace

from bs4 import Tag

LEADING_SYMBOLS = {"$", "(", "$(", "€", "£", "#"}
TRAILING_SYMBOLS = {")", "%", ")%", "%)"}
FOOTNOTE_MARKER_PATTERN = re.compile(r"^(\([a-z]{1,2}\)\s?)+$")  # '(a)', '(b) (c)', '(b)(c)'
YEAR_PATTERN = re.compile(r"^(19|20)\d{2}$")
DATA_VALUE_PATTERN = re.compile(
    r"^([$€£]?\(?[$€£]?-?\d[\d,]*(\.\d+)?\)?%?|[$€£]?[—–-])(\s?\([a-z]{1,2}\))*$"
)
MIN_DATA_VALUES_FOR_DATA_TABLE = 4
SPACE_AFTER_OPEN_PAREN = re.compile(r"\(\s+")
SPACE_BEFORE_CLOSE_PAREN = re.compile(r"\s+\)")
SPACE_AFTER_CURRENCY = re.compile(r"([$€£])\s+(?=[\d(])")
SPACE_BEFORE_PERCENT = re.compile(r"(?<=\d)\s+%")
SMALL_INTEGER_PATTERN = re.compile(r"^\d{1,3}$")


@dataclass(frozen=True)
class TableRow:
    label: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class ConvertedTable:
    caption: str
    column_headers: tuple[str, ...]
    body_rows: tuple[TableRow, ...]
    columns_aligned: bool

    @property
    def column_count(self) -> int:
        if self.column_headers:
            return len(self.column_headers)
        return max((len(body_row.values) for body_row in self.body_rows), default=0)

    def to_markdown(self) -> str:
        column_count = self.column_count
        header_cells = (
            ["", *self.column_headers] if self.column_headers else [""] * (column_count + 1)
        )
        markdown_lines = [
            _markdown_row(header_cells),
            _markdown_row(["---", *(["---:"] * column_count)]),
        ]
        for body_row in self.body_rows:
            missing_cell_count = max(0, column_count - len(body_row.values))
            markdown_lines.append(
                _markdown_row([body_row.label, *body_row.values, *([""] * missing_cell_count)])
            )
        table_markdown = "\n".join(markdown_lines)
        if not self.columns_aligned:
            table_markdown += (
                "\n\n_Note: some rows have fewer or more values than columns; "
                "their column positions may be inaccurate._"
            )
        return f"{self.caption}\n\n{table_markdown}" if self.caption else table_markdown


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace, including non-breaking spaces (\\xa0), to single spaces."""
    return " ".join(text.split())


def tidy_cell_text(cell_text: str) -> str:
    """Remove spaces that span boundaries add inside numbers: '( 57 )' -> '(57)', '$ 9' -> '$9'."""
    tidied_text = normalize_whitespace(cell_text)
    tidied_text = SPACE_AFTER_OPEN_PAREN.sub("(", tidied_text)
    tidied_text = SPACE_BEFORE_CLOSE_PAREN.sub(")", tidied_text)
    tidied_text = SPACE_AFTER_CURRENCY.sub(r"\1", tidied_text)
    return SPACE_BEFORE_PERCENT.sub("%", tidied_text)


def looks_like_page_index(table_rows: list[TableRow]) -> bool:
    """An index of statements with page numbers: every value is a small, ascending integer."""
    data_values = [
        row_value
        for table_row in table_rows
        for row_value in table_row.values
        if is_data_value(row_value)
    ]
    if len(data_values) < 3 or not all(SMALL_INTEGER_PATTERN.match(value) for value in data_values):
        return False
    page_numbers = [int(data_value) for data_value in data_values]
    return page_numbers == sorted(page_numbers)


def is_data_value(cell_text: str) -> bool:
    return bool(DATA_VALUE_PATTERN.match(cell_text)) and not YEAR_PATTERN.match(cell_text)


def merge_split_cells(cell_texts: list[str]) -> list[str]:
    """Join cells a filing split apart: '$' + '1,234' -> '$1,234'; '(' + '5' + ')' -> '(5)'."""
    merged_tokens: list[str] = []
    pending_prefix = ""
    for cell_text in cell_texts:
        if not cell_text:
            continue
        if cell_text in LEADING_SYMBOLS:
            pending_prefix += cell_text
            continue
        if merged_tokens and cell_text in TRAILING_SYMBOLS:
            merged_tokens[-1] += cell_text
            continue
        if merged_tokens and FOOTNOTE_MARKER_PATTERN.match(cell_text):
            merged_tokens[-1] += f" {cell_text}"
            continue
        merged_tokens.append(pending_prefix + cell_text)
        pending_prefix = ""
    if pending_prefix:
        merged_tokens.append(pending_prefix)
    return merged_tokens


def _rowspan_of(cell_element: Tag) -> int:
    rowspan_text = str(cell_element.get("rowspan") or "1").strip()
    return int(rowspan_text) if rowspan_text.isdigit() else 1


def read_table_rows(html_table: Tag) -> list[TableRow]:
    table_rows: list[TableRow] = []
    label_column_rows_still_covered = 0

    for row_element in html_table.find_all("tr"):
        if not isinstance(row_element, Tag):
            continue
        cell_elements = [
            cell_element
            for cell_element in row_element.find_all(["td", "th"])
            if isinstance(cell_element, Tag)
        ]
        cell_texts = [
            tidy_cell_text(cell_element.get_text(" ", strip=True)) for cell_element in cell_elements
        ]

        # A cell with rowspan=N in the label column also fills that column in the next N-1 rows,
        # so those rows have no label cell of their own: put an empty one back.
        if label_column_rows_still_covered > 0:
            label_column_rows_still_covered -= 1
            cell_texts = ["", *cell_texts]
        elif cell_elements:
            label_column_rows_still_covered = max(0, _rowspan_of(cell_elements[0]) - 1)

        if not any(cell_texts):
            continue

        row_label = cell_texts[0]
        row_values = merge_split_cells(cell_texts[1:])
        # A footnote marker straight after the label belongs to the label.
        while row_values and FOOTNOTE_MARKER_PATTERN.match(row_values[0]):
            row_label = f"{row_label} {row_values.pop(0)}".strip()
        table_rows.append(TableRow(label=row_label, values=tuple(row_values)))
    return table_rows


def is_data_table(table_rows: list[TableRow]) -> bool:
    data_value_count = sum(
        1 for table_row in table_rows for row_value in table_row.values if is_data_value(row_value)
    )
    return data_value_count >= MIN_DATA_VALUES_FOR_DATA_TABLE and not looks_like_page_index(
        table_rows
    )


def _contains_data_value(table_row: TableRow) -> bool:
    return any(is_data_value(row_value) for row_value in table_row.values)


def _is_header_row(table_row: TableRow) -> bool:
    """Starts a header block: 2+ values, none of them data (years and dates are allowed)."""
    return len(table_row.values) >= 2 and not _contains_data_value(table_row)


def _continues_header_block(table_row: TableRow) -> bool:
    """A further header level, e.g. 'Reported | Adjustments | Managed' under each year."""
    return len(table_row.values) >= 1 and not _contains_data_value(table_row)


def _dominant_body_value_count(body_rows: list[TableRow]) -> int:
    value_count_frequencies = Counter(
        len(body_row.values) for body_row in body_rows if _contains_data_value(body_row)
    )
    return value_count_frequencies.most_common(1)[0][0] if value_count_frequencies else 0


def _choose_column_headers(
    header_rows: list[TableRow], body_rows: list[TableRow]
) -> tuple[str, ...]:
    """Pick the header level that matches the body's value count.

    If the level above divides it evenly, prefix each sub-header with its parent.
    """
    dominant_value_count = _dominant_body_value_count(body_rows)
    matching_row_indexes = [
        header_row_index
        for header_row_index, header_row in enumerate(header_rows)
        if len(header_row.values) == dominant_value_count
    ]
    if not matching_row_indexes:
        return max(header_rows, key=lambda header_row: len(header_row.values)).values

    chosen_row_index = matching_row_indexes[-1]
    sub_headers = header_rows[chosen_row_index].values
    parent_row = next(
        (
            header_row
            for header_row in reversed(header_rows[:chosen_row_index])
            if len(header_row.values) >= 2
        ),
        None,
    )
    if (
        parent_row is None
        or len(parent_row.values) >= len(sub_headers)
        or len(sub_headers) % len(parent_row.values) != 0
    ):
        return sub_headers

    group_size = len(sub_headers) // len(parent_row.values)
    return tuple(
        f"{parent_row.values[sub_header_position // group_size]} {sub_header}"
        for sub_header_position, sub_header in enumerate(sub_headers)
    )


def convert_table(table_rows: list[TableRow]) -> ConvertedTable:
    header_start_index = next(
        (row_index for row_index, table_row in enumerate(table_rows) if _is_header_row(table_row)),
        None,
    )

    if header_start_index is None:
        caption_rows: list[TableRow] = []
        body_rows = table_rows
        column_headers: tuple[str, ...] = ()
    else:
        header_end_index = header_start_index + 1
        while header_end_index < len(table_rows) and _continues_header_block(
            table_rows[header_end_index]
        ):
            header_end_index += 1
        header_rows = table_rows[header_start_index:header_end_index]
        body_rows = table_rows[header_end_index:]
        caption_rows = [
            *table_rows[:header_start_index],
            *(
                TableRow(label=header_row.label, values=())
                for header_row in header_rows
                if header_row.label
            ),
        ]
        column_headers = _choose_column_headers(header_rows, body_rows)

    caption = normalize_whitespace(
        " ".join(" ".join([caption_row.label, *caption_row.values]) for caption_row in caption_rows)
    )
    draft_table = ConvertedTable(
        caption=caption,
        column_headers=column_headers,
        body_rows=tuple(body_rows),
        columns_aligned=True,
    )
    # Only rows that contain numbers can be misaligned; sub-heading rows inside the body can't.
    columns_aligned = all(
        len(body_row.values) == draft_table.column_count
        for body_row in body_rows
        if _contains_data_value(body_row)
    )
    return replace(draft_table, columns_aligned=columns_aligned)


def _markdown_row(cell_texts: list[str]) -> str:
    escaped_cells = [cell_text.replace("|", "\\|") for cell_text in cell_texts]
    return "| " + " | ".join(escaped_cells) + " |"
