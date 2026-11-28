from ingestion.chunkers import (
    FIXED_WINDOW_TOKENS,
    LAYOUT_TARGET_TOKENS,
    DocumentContext,
    chunk_fixed_v1,
    chunk_layout_v1,
    count_tokens,
)

ACME_CONTEXT = DocumentContext(company_name="Acme Corp", fiscal_year=2025, form_type="10-K")


def make_block(
    block_index: int,
    text: str,
    block_type: str = "text",
    section_id: str = "Item 7",
    section_title: str = "Item 7. MD&A",
) -> dict:
    return {
        "block_index": block_index,
        "block_type": block_type,
        "section_id": section_id,
        "section_title": section_title,
        "text": text,
        "columns_aligned": True if block_type == "table" else None,
    }


def build_table_markdown(row_count: int) -> str:
    table_rows = [
        f"| Row {row_number} | {row_number * 10} | {row_number * 9} |"
        for row_number in range(row_count)
    ]
    return "\n".join(
        [
            "Year ended December 31, (in millions)",
            "",
            "|  | 2025 | 2024 |",
            "| --- | ---: | ---: |",
            *table_rows,
        ]
    )


# ---------------------------------------------------------------- fixed_v1


def test_fixed_windows_respect_size_and_cover_whole_document():
    long_text_blocks = [make_block(block_index, "word " * 500) for block_index in range(3)]
    fixed_chunks = chunk_fixed_v1(long_text_blocks)

    assert len(fixed_chunks) >= 3
    assert fixed_chunks[0].token_count == FIXED_WINDOW_TOKENS
    assert all(chunk.token_count <= FIXED_WINDOW_TOKENS for chunk in fixed_chunks)
    assert fixed_chunks[0].source_block_start == 0
    assert fixed_chunks[-1].source_block_end == 2


# ---------------------------------------------------------------- layout_v1


def test_layout_starts_every_chunk_with_context_line():
    layout_chunks = chunk_layout_v1([make_block(0, "Revenue grew 5%.")], ACME_CONTEXT)
    assert layout_chunks[0].chunk_text.startswith("Acme Corp — FY2025 10-K — Item 7. MD&A\n\n")


def test_layout_groups_small_blocks_in_same_section():
    small_blocks = [
        make_block(block_index, f"Paragraph {block_index}.") for block_index in range(3)
    ]
    layout_chunks = chunk_layout_v1(small_blocks, ACME_CONTEXT)

    assert len(layout_chunks) == 1
    assert (layout_chunks[0].source_block_start, layout_chunks[0].source_block_end) == (0, 2)


def test_layout_never_crosses_sections():
    two_section_blocks = [
        make_block(0, "MD&A text."),
        make_block(
            1, "Market risk text.", section_id="Item 7A", section_title="Item 7A. Market Risk"
        ),
    ]
    layout_chunks = chunk_layout_v1(two_section_blocks, ACME_CONTEXT)
    assert [chunk.section_id for chunk in layout_chunks] == ["Item 7", "Item 7A"]


def test_short_title_attaches_to_following_table():
    title_and_table_blocks = [
        make_block(0, "Consolidated balance sheets", block_type="heading"),
        make_block(1, build_table_markdown(row_count=3), block_type="table"),
    ]
    layout_chunks = chunk_layout_v1(title_and_table_blocks, ACME_CONTEXT)

    assert len(layout_chunks) == 1
    table_chunk = layout_chunks[0]
    assert table_chunk.chunk_type == "table"
    assert "Consolidated balance sheets" in table_chunk.chunk_text
    assert (table_chunk.source_block_start, table_chunk.source_block_end) == (0, 1)


def test_large_table_is_split_by_rows_with_header_repeated():
    large_table_blocks = [make_block(0, build_table_markdown(row_count=300), block_type="table")]
    layout_chunks = chunk_layout_v1(large_table_blocks, ACME_CONTEXT)

    assert len(layout_chunks) > 1
    assert all(chunk.chunk_type == "table" for chunk in layout_chunks)
    assert all("|  | 2025 | 2024 |" in chunk.chunk_text for chunk in layout_chunks)
    assert all("(in millions)" in chunk.chunk_text for chunk in layout_chunks)
    total_rows_across_pieces = sum(chunk.chunk_text.count("| Row ") for chunk in layout_chunks)
    assert total_rows_across_pieces == 300  # nothing lost, nothing duplicated


def test_long_paragraph_is_split_at_sentence_boundaries():
    long_paragraph = " ".join(
        f"This is sentence number {sentence_number}." for sentence_number in range(300)
    )
    layout_chunks = chunk_layout_v1([make_block(0, long_paragraph)], ACME_CONTEXT)

    assert len(layout_chunks) > 1
    for layout_chunk in layout_chunks:
        body_text = layout_chunk.chunk_text.split("\n\n", 1)[1]
        assert body_text.endswith(".")  # never cut mid-sentence
        assert count_tokens(body_text) <= LAYOUT_TARGET_TOKENS
