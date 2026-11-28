"""Turn parsed filing blocks into retrievable chunks.

fixed_v1  - naive baseline (Experiment 0): fixed token windows over the whole document,
            ignoring sections and tables, with no context line.
layout_v1 - section-aware chunks, each starting with a context line (company, year, section);
            tables kept whole, or split by rows with caption and header repeated.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import tiktoken

FIXED_V1 = "fixed_v1"
LAYOUT_V1 = "layout_v1"

FIXED_WINDOW_TOKENS = 512
FIXED_OVERLAP_TOKENS = 64

LAYOUT_TARGET_TOKENS = 500
LAYOUT_MAX_TABLE_TOKENS = 1000
TABLE_TITLE_MAX_TOKENS = 30

SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+")

BlockDict = dict[str, Any]  # one parsed block, as stored in data/processed JSON


@dataclass(frozen=True)
class DocumentContext:
    company_name: str
    fiscal_year: int
    form_type: str


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    chunk_type: str  # 'text' or 'table'
    section_id: str
    section_title: str
    chunk_text: str
    token_count: int
    source_block_start: int
    source_block_end: int


@lru_cache
def get_tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    # disallowed_special=() so filing text that happens to contain e.g. '<|endoftext|>' can't crash.
    return len(get_tokenizer().encode(text, disallowed_special=()))


# ---------------------------------------------------------------- fixed_v1 (baseline)


def chunk_fixed_v1(blocks: Sequence[BlockDict]) -> list[Chunk]:
    """Concatenate every block, then cut fixed windows of tokens with overlap."""
    tokenizer = get_tokenizer()
    separator_tokens = tokenizer.encode("\n\n")

    document_tokens: list[int] = []
    token_block_indexes: list[int] = []  # which block each token came from
    for block in blocks:
        block_tokens = tokenizer.encode(block["text"], disallowed_special=()) + separator_tokens
        document_tokens.extend(block_tokens)
        token_block_indexes.extend([block["block_index"]] * len(block_tokens))

    blocks_by_index = {block["block_index"]: block for block in blocks}
    window_step = FIXED_WINDOW_TOKENS - FIXED_OVERLAP_TOKENS
    chunks: list[Chunk] = []

    for window_start in range(0, len(document_tokens), window_step):
        window_end = window_start + FIXED_WINDOW_TOKENS
        window_tokens = document_tokens[window_start:window_end]
        window_block_indexes = token_block_indexes[window_start:window_end]
        first_block = blocks_by_index[window_block_indexes[0]]
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                chunk_type="text",
                section_id=first_block["section_id"],
                section_title=first_block["section_title"],
                chunk_text=tokenizer.decode(window_tokens).strip(),
                token_count=len(window_tokens),
                source_block_start=window_block_indexes[0],
                source_block_end=window_block_indexes[-1],
            )
        )
        if window_end >= len(document_tokens):
            break

    return chunks


# ---------------------------------------------------------------- layout_v1


def build_context_line(
    document_context: DocumentContext, section_id: str, section_title: str
) -> str:
    """e.g. 'JPMorgan Chase & Co. — FY2025 10-K — Item 7: Management's discussion and analysis'."""
    if section_title.lower().startswith(section_id.lower()):
        section_label = section_title  # e.g. 'Item 7. Management's Discussion...' already names it
    else:
        section_label = f"{section_id}: {section_title}"
    return (
        f"{document_context.company_name} — FY{document_context.fiscal_year} "
        f"{document_context.form_type} — {section_label}"
    )


def split_text_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Split at sentence boundaries; hard-cut only sentences that are longer than max_tokens."""
    if count_tokens(text) <= max_tokens:
        return [text]

    tokenizer = get_tokenizer()
    text_pieces: list[str] = []
    current_sentences: list[str] = []
    current_token_count = 0

    def flush_sentences() -> None:
        nonlocal current_token_count
        if current_sentences:
            text_pieces.append(" ".join(current_sentences))
            current_sentences.clear()
            current_token_count = 0

    for sentence in SENTENCE_BOUNDARY_PATTERN.split(text):
        sentence_token_count = count_tokens(sentence)
        if sentence_token_count > max_tokens:
            flush_sentences()
            sentence_tokens = tokenizer.encode(sentence, disallowed_special=())
            for piece_start in range(0, len(sentence_tokens), max_tokens):
                text_pieces.append(
                    tokenizer.decode(sentence_tokens[piece_start : piece_start + max_tokens])
                )
            continue
        if current_sentences and current_token_count + sentence_token_count > max_tokens:
            flush_sentences()
        current_sentences.append(sentence)
        current_token_count += sentence_token_count

    flush_sentences()
    return text_pieces


def split_table_markdown(table_markdown: str, max_tokens: int) -> list[str]:
    """Split a large Markdown table by rows, repeating caption, header and any trailing note."""
    if count_tokens(table_markdown) <= max_tokens:
        return [table_markdown]

    markdown_lines = table_markdown.splitlines()
    table_line_indexes = [
        line_index
        for line_index, markdown_line in enumerate(markdown_lines)
        if markdown_line.startswith("|")
    ]
    if len(table_line_indexes) < 3:  # not a recognisable table; fall back to text splitting
        return split_text_by_tokens(table_markdown, max_tokens)

    first_table_line_index, last_table_line_index = table_line_indexes[0], table_line_indexes[-1]
    caption_text = "\n".join(markdown_lines[:first_table_line_index]).strip()
    table_lines = markdown_lines[first_table_line_index : last_table_line_index + 1]
    trailing_text = "\n".join(markdown_lines[last_table_line_index + 1 :]).strip()
    header_lines, row_lines = table_lines[:2], table_lines[2:]

    def assemble_piece(piece_row_lines: list[str]) -> str:
        piece_parts = [caption_text, "\n".join([*header_lines, *piece_row_lines]), trailing_text]
        return "\n\n".join(piece_part for piece_part in piece_parts if piece_part)

    row_token_budget = max(1, max_tokens - count_tokens(assemble_piece([])))
    table_pieces: list[str] = []
    current_row_lines: list[str] = []
    current_row_token_count = 0

    for row_line in row_lines:
        row_token_count = count_tokens(row_line) + 1  # +1 for the newline
        if current_row_lines and current_row_token_count + row_token_count > row_token_budget:
            table_pieces.append(assemble_piece(current_row_lines))
            current_row_lines = []
            current_row_token_count = 0
        current_row_lines.append(row_line)
        current_row_token_count += row_token_count

    if current_row_lines:
        table_pieces.append(assemble_piece(current_row_lines))
    return table_pieces


def _section_key(block: BlockDict) -> tuple[str, str]:
    return block["section_id"], block["section_title"]


def chunk_layout_v1(blocks: Sequence[BlockDict], document_context: DocumentContext) -> list[Chunk]:
    chunks: list[Chunk] = []
    pending_blocks: list[tuple[BlockDict, int]] = []  # (block, its token count)

    def pending_token_count() -> int:
        return sum(block_token_count for _, block_token_count in pending_blocks)

    def emit_chunk(
        chunk_type: str,
        anchor_block: BlockDict,
        body_text: str,
        source_block_start: int,
        source_block_end: int,
    ) -> None:
        context_line = build_context_line(
            document_context, anchor_block["section_id"], anchor_block["section_title"]
        )
        chunk_text = f"{context_line}\n\n{body_text}"
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                chunk_type=chunk_type,
                section_id=anchor_block["section_id"],
                section_title=anchor_block["section_title"],
                chunk_text=chunk_text,
                token_count=count_tokens(chunk_text),
                source_block_start=source_block_start,
                source_block_end=source_block_end,
            )
        )

    def flush_pending() -> None:
        if not pending_blocks:
            return
        first_block, last_block = pending_blocks[0][0], pending_blocks[-1][0]
        body_text = "\n\n".join(pending_block["text"] for pending_block, _ in pending_blocks)
        emit_chunk(
            "text", first_block, body_text, first_block["block_index"], last_block["block_index"]
        )
        pending_blocks.clear()

    for block in blocks:
        block_token_count = count_tokens(block["text"])

        if pending_blocks and _section_key(block) != _section_key(pending_blocks[0][0]):
            flush_pending()

        if block["block_type"] == "table":
            if pending_blocks and pending_token_count() <= TABLE_TITLE_MAX_TOKENS:
                # Only a short title (e.g. 'Consolidated balance sheets') is pending: it becomes
                # the table's title rather than a tiny chunk of its own.
                table_title = "\n\n".join(
                    pending_block["text"] for pending_block, _ in pending_blocks
                )
                source_block_start = pending_blocks[0][0]["block_index"]
                pending_blocks.clear()
            else:
                last_pending = pending_blocks[-1] if pending_blocks else None
                is_short_title = (
                    last_pending is not None and last_pending[1] <= TABLE_TITLE_MAX_TOKENS
                )
                table_title = last_pending[0]["text"] if last_pending and is_short_title else ""
                source_block_start = block["block_index"]
                flush_pending()

            for table_piece in split_table_markdown(block["text"], LAYOUT_MAX_TABLE_TOKENS):
                body_text = f"{table_title}\n\n{table_piece}" if table_title else table_piece
                emit_chunk("table", block, body_text, source_block_start, block["block_index"])
            continue

        if block["block_type"] == "heading":
            flush_pending()

        if block_token_count > LAYOUT_TARGET_TOKENS:
            flush_pending()
            for text_piece in split_text_by_tokens(block["text"], LAYOUT_TARGET_TOKENS):
                emit_chunk("text", block, text_piece, block["block_index"], block["block_index"])
            continue

        if pending_token_count() + block_token_count > LAYOUT_TARGET_TOKENS:
            flush_pending()
        pending_blocks.append((block, block_token_count))

    flush_pending()
    return chunks
