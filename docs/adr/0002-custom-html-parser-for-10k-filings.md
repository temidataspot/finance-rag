# ADR 0002: Custom HTML parser for 10-K filings, with measured table alignment

**Status:** Accepted
**Date:** 2026-11-28

## Context

EDGAR 10-K filings are inline-XBRL HTML, not PDF. They contain hidden XBRL data, layout
tables, page furniture, and financial tables whose visible cells are split across several
HTML cells ('$' | '1,234' | ')'), with colspan and rowspan used inconsistently between
header and body rows.

Filers also structure the document differently:
- Apple, Microsoft, J&J, Coca-Cola: Item headings as plain blocks.
- Amazon, Walmart, ExxonMobil: Item headings inside one-row layout tables.
- JPMorgan and ExxonMobil: the 10-K is a **wrapper** — Items 7 and 8 only point to an
  Annual Report / Financial Section appended after Item 15, with its own headings
  ("Management's discussion and analysis" vs the full-length MD&A title).

General-purpose parsers (Docling, Unstructured) target PDFs and add heavy ML dependencies,
while the HTML already carries the structure we need.

## Decision

A focused parser (BeautifulSoup + lxml) turning each filing into ordered heading / text /
table blocks, each tagged with its 10-K Item:

- Remove the hidden XBRL header, `display:none` elements, page numbers and running
  headers/footers (including those laid out as tables).
- Skip tables of contents and page-index tables; layout tables are flattened to text and
  classified exactly like other text, so headings inside them are detected.
- After the last Item, map an explicit, exact-match list of Annual Report headings back to
  their Item. Exact matching is deliberate: fuzzy rules would also match sentences that
  merely *mention* a section. New filers may need new entries; the parse report's
  Item 7 / Item 8 block counts make gaps visible.
- Convert data tables to Markdown, aligning values to headers **by order after merging split
  cells**, not by grid position (JPM's body grid is offset from its header grid).
- Handle rowspan in the label column, multi-level headers (prefixing sub-headers with their
  parent when the split is even), multiple footnote markers, and rank symbols.
- Never guess: tables whose rows can't be aligned are flagged `columns_aligned=False`, and
  their Markdown carries a visible warning so the model can hedge.
- Output is versioned (`PARSER_VERSION`) and cached by source hash. Any parser change after
  a version is committed must bump the version.

## Results (parser html_v1, 24 filings, 8 companies)

- Item 7 and Item 8 content found for all 24 filings (previously 0 for AMZN, WMT, XOM and
  only pointer text for JPM and XOM's Item 7).
- 2,376 data tables; **82.0% fully aligned**, 18.0% flagged.
- JPM FY2025 tables went from 55% to 83% aligned through four diagnosed fixes: rowspan
  headers, multi-level headers, multiple footnote markers, ignoring sub-heading rows.

## Known limitations

- **Sparse rows**: values present in only some columns are placed in order, so they can land
  under the wrong column (the table is flagged and warned).
- **Uneven multi-level headers** (e.g. "Period-end" over 2 columns, "Average" over 3).
- Annual Report heading map must be extended for new wrapper-style filers.

## Next

If evaluation shows table questions failing on flagged tables, implement position-aware
alignment (calibrating column slots from each table's own complete rows) as parser `html_v2`
and compare against v1 on the eval set.