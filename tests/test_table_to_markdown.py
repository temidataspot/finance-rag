from bs4 import BeautifulSoup, Tag

from ingestion.table_to_markdown import (
    convert_table,
    is_data_table,
    merge_split_cells,
    read_table_rows,
)

CellSpec = tuple[str, int]  # (cell text, colspan)


def build_html_table(rows_of_cells: list[list[CellSpec]]) -> Tag:
    rows_html = "".join(
        "<tr>"
        + "".join(f'<td colspan="{colspan}">{cell_text}</td>' for cell_text, colspan in row_cells)
        + "</tr>"
        for row_cells in rows_of_cells
    )
    table_soup = BeautifulSoup(f"<table>{rows_html}</table>", "lxml")
    html_table = table_soup.find("table")
    assert isinstance(html_table, Tag)
    return html_table


# Copied from the inspection of AAPL FY2024: header and body grids happen to line up.
APPLE_INCOME_STATEMENT_ROWS: list[list[CellSpec]] = [
    [("", 1)] * 18,
    [("", 3), ("Years ended", 15)],
    [
        ("", 3),
        ("September 28, 2024", 3),
        ("", 3),
        ("September 30, 2023", 3),
        ("", 3),
        ("September 24, 2022", 3),
    ],
    [("Net sales:", 3), ("", 3), ("", 3), ("", 3), ("", 3), ("", 3)],
    [
        ("Products", 3),
        ("$", 1),
        ("294,866", 1),
        ("", 1),
        ("", 3),
        ("$", 1),
        ("298,085", 1),
        ("", 1),
        ("", 3),
        ("$", 1),
        ("316,199", 1),
        ("", 1),
    ],
    [
        ("Services", 3),
        ("96,169", 2),
        ("", 1),
        ("", 3),
        ("85,200", 2),
        ("", 1),
        ("", 3),
        ("78,129", 2),
        ("", 1),
    ],
    [
        ("Total net sales", 3),
        ("391,035", 2),
        ("", 1),
        ("", 3),
        ("383,285", 2),
        ("", 1),
        ("", 3),
        ("394,328", 2),
        ("", 1),
    ],
]

# Copied from the inspection of JPM FY2025: body values sit 2+ grid columns right of headers.
JPM_SELECTED_DATA_ROWS: list[list[CellSpec]] = [
    [("As of or for the year ended December 31, (in millions)", 3)] + [("", 3)] * 9,
    [("", 3), ("2025", 3), ("", 3), ("2024", 3), ("", 3), ("2023", 3), ("", 3), ("", 3), ("", 3)],
    [("Selected income statement data", 3)] + [("", 3)] * 9,
    [
        ("Total net revenue", 3),
        ("", 3),
        ("$", 1),
        ("182,447", 1),
        ("", 1),
        ("", 3),
        ("$", 1),
        ("177,556", 1),
        ("", 1),
        ("(g)", 3),
        ("$", 1),
        ("158,104", 1),
        ("", 1),
        ("", 3),
        ("", 3),
        ("", 3),
    ],
    [
        ("Provision for credit losses", 3),
        ("", 3),
        ("14,212", 2),
        ("", 1),
        ("(e)", 3),
        ("10,678", 2),
        ("", 1),
        ("", 3),
        ("9,320", 2),
        ("", 1),
        ("", 3),
        ("", 3),
        ("", 3),
    ],
]


def test_merge_joins_currency_negative_and_percent_cells():
    assert merge_split_cells(["$", "(", "1,234", ")"]) == ["$(1,234)"]
    assert merge_split_cells(["12.5", "%"]) == ["12.5%"]
    assert merge_split_cells(["", "$", "182,447", "", "(g)"]) == ["$182,447 (g)"]


def test_apple_values_align_under_correct_years():
    converted_table = convert_table(read_table_rows(build_html_table(APPLE_INCOME_STATEMENT_ROWS)))

    assert converted_table.caption == "Years ended"
    assert converted_table.column_headers == (
        "September 28, 2024",
        "September 30, 2023",
        "September 24, 2022",
    )
    assert converted_table.columns_aligned
    table_markdown = converted_table.to_markdown()
    assert "| Products | $294,866 | $298,085 | $316,199 |" in table_markdown
    assert "| Services | 96,169 | 85,200 | 78,129 |" in table_markdown


def test_jpm_values_align_despite_offset_grid():
    converted_table = convert_table(read_table_rows(build_html_table(JPM_SELECTED_DATA_ROWS)))

    assert converted_table.caption == "As of or for the year ended December 31, (in millions)"
    assert converted_table.column_headers == ("2025", "2024", "2023")
    assert converted_table.columns_aligned
    table_markdown = converted_table.to_markdown()
    assert "| Total net revenue | $182,447 | $177,556 (g) | $158,104 |" in table_markdown
    assert "| Provision for credit losses | 14,212 (e) | 10,678 | 9,320 |" in table_markdown


def test_row_with_missing_value_is_flagged_not_guessed():
    misaligned_rows: list[list[CellSpec]] = [
        [("", 1), ("2025", 1), ("2024", 1), ("2023", 1)],
        [("Revenue", 1), ("100", 1), ("90", 1)],
    ]
    converted_table = convert_table(read_table_rows(build_html_table(misaligned_rows)))
    assert not converted_table.columns_aligned


def test_bullet_layout_table_is_not_a_data_table():
    bullet_rows: list[list[CellSpec]] = [
        [("•", 1), ("Changes in interest rates could affect results.", 1)],
        [("•", 1), ("Cybersecurity incidents could disrupt operations.", 1)],
    ]
    assert not is_data_table(read_table_rows(build_html_table(bullet_rows)))


def test_financial_table_is_a_data_table():
    assert is_data_table(read_table_rows(build_html_table(APPLE_INCOME_STATEMENT_ROWS)))


def test_spaced_negative_inside_one_cell_is_tidied():
    spaced_negative_rows: list[list[CellSpec]] = [
        [("", 1), ("2025", 1), ("2024", 1)],
        [("Investment securities losses", 1), ("( 57 )", 1), ("( 1,021 )", 1)],
    ]
    converted_table = convert_table(read_table_rows(build_html_table(spaced_negative_rows)))
    assert converted_table.body_rows[0].values == ("(57)", "(1,021)")


def test_page_index_table_is_not_a_data_table():
    page_index_rows: list[list[CellSpec]] = [
        [("Index to Consolidated Financial Statements", 1), ("Page", 1)],
        [("Consolidated Statements of Operations", 1), ("29", 1)],
        [("Consolidated Balance Sheets", 1), ("31", 1)],
        [("Notes to Consolidated Financial Statements", 1), ("34", 1)],
        [("Reports of Independent Registered Public Accounting Firm", 1), ("48", 1)],
    ]
    assert not is_data_table(read_table_rows(build_html_table(page_index_rows)))


def test_caption_cell_with_rowspan_does_not_swallow_first_year():
    jpm_style_table_html = (
        "<table>"
        "<tr><td rowspan='2'>Year ended December 31, (in millions)</td></tr>"
        "<tr><td>2025</td><td>2024</td><td>Change</td></tr>"
        "<tr><td>Net income</td><td>57,048</td><td>58,471</td><td>(2)</td></tr>"
        "</table>"
    )
    html_table = BeautifulSoup(jpm_style_table_html, "lxml").find("table")
    assert isinstance(html_table, Tag)

    converted_table = convert_table(read_table_rows(html_table))

    assert converted_table.caption == "Year ended December 31, (in millions)"
    assert converted_table.column_headers == ("2025", "2024", "Change")
    assert converted_table.columns_aligned


def test_two_level_header_is_combined():
    two_level_header_rows: list[list[CellSpec]] = [
        [("", 1), ("2025", 2), ("2024", 2)],
        [("(in millions)", 1), ("Reported", 1), ("Managed", 1), ("Reported", 1), ("Managed", 1)],
        [("Total net revenue", 1), ("182,447", 1), ("185,581", 1), ("177,556", 1), ("180,593", 1)],
    ]
    converted_table = convert_table(read_table_rows(build_html_table(two_level_header_rows)))

    assert converted_table.column_headers == (
        "2025 Reported",
        "2025 Managed",
        "2024 Reported",
        "2024 Managed",
    )
    assert converted_table.caption == "(in millions)"
    assert converted_table.columns_aligned


def test_multiple_footnote_markers_attach_to_previous_value():
    assert merge_split_cells(["12,462", "(b) (c)", "5,609"]) == ["12,462 (b) (c)", "5,609"]
    assert merge_split_cells(["$756", "(b)(c)", "$—"]) == ["$756 (b)(c)", "$—"]


def test_subheading_row_without_numbers_does_not_flag_table():
    rows_with_subheading: list[list[CellSpec]] = [
        [("", 1), ("2025", 1), ("2024", 1)],
        [("Revenue", 1), ("100", 1), ("90", 1)],
        [("", 1), ("Derivatives recorded in income", 1)],
        [("Expenses", 1), ("60", 1), ("55", 1)],
    ]
    converted_table = convert_table(read_table_rows(build_html_table(rows_with_subheading)))
    assert converted_table.columns_aligned


def test_rank_symbol_merges_with_number():
    assert merge_split_cells(["#", "2", "8.3%", "#", "1", "9.2%"]) == ["#2", "8.3%", "#1", "9.2%"]


def test_misaligned_table_markdown_carries_a_warning():
    misaligned_rows: list[list[CellSpec]] = [
        [("", 1), ("2025", 1), ("2024", 1), ("Change", 1)],
        [("Return on common equity", 1), ("17%", 1), ("18%", 1)],
    ]
    converted_table = convert_table(read_table_rows(build_html_table(misaligned_rows)))
    assert "column positions may be inaccurate" in converted_table.to_markdown()


def test_aligned_table_markdown_has_no_warning():
    converted_table = convert_table(read_table_rows(build_html_table(APPLE_INCOME_STATEMENT_ROWS)))
    assert "column positions may be inaccurate" not in converted_table.to_markdown()
