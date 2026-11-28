# ADR 0003: Layout-aware chunking with context lines, measured against a fixed-size baseline

**Status:** Accepted
**Date:** 2026-11-28

## Context

Parsed filings are ordered heading / text / table blocks tagged with their 10-K Item
(ADR 0002). Chunks are what retrieval searches and what the model reads, so how blocks are
grouped directly limits answer quality. A chunk such as "Net revenue was $182.4 billion"
carries no company or year on its own, and the corpus holds 8 companies × 3 years.

## Decision

Two chunkers are stored side by side (`chunks.chunker_version`), so they can be compared
on the same evaluation set:

- **`fixed_v1` (baseline, Experiment 0):** concatenate all blocks, cut 512-token windows
  with 64-token overlap. No context line. Deliberately naive.
- **`layout_v1`:** group consecutive blocks up to ~500 tokens; never cross a section
  boundary; headings start a new chunk; tables are their own chunks, and tables over
  1,000 tokens are split by rows with caption, header and alignment note repeated; a short
  title immediately before a table is attached to it; over-long paragraphs split at sentence
  boundaries. Every chunk starts with a context line:
  `<company> — FY<year> <form> — <section>`.

Tokens are counted with tiktoken `cl100k_base` as a consistent ruler, independent of the
embedding model chosen later. Each chunk stores `section_id` (migration 002) for filtering,
and `source_block_start/end` for tracing answers back to the parsed filing.

Chunking is idempotent: existing chunks are kept unless `--rebuild` is passed, because
embeddings attach to chunk rows and re-chunking forces re-embedding.

## Results (24 filings)

| | fixed_v1 | layout_v1 |
|---|---|---|
| Chunks | 6,034 | 8,450 |
| Mean / max tokens | 511 / 512 | 346 / 1,049 |
| Chunks mixing two Items | 344 (5.7%) | 0 |
| Tables appearing in >1 chunk | 1,628 of 2,376 (68.5%) | 122 (5.1%), header repeated |

Notes: the fixed_v1 split figure slightly overcounts (tables inside the 64-token overlap
appear in two windows). The layout_v1 maximum exceeds 1,000 because the context line and
table title are added after the table piece is sized.

## Consequences

- The evaluation can attribute quality differences to chunking alone.
- layout_v1 produces ~40% more chunks (smaller, focused), which increases embedding cost
  and index size slightly.