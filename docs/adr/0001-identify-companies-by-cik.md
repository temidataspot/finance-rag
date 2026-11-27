# ADR 0001: Identify companies by CIK, not ticker

**Status:** Accepted
**Date:** 2026-11-27

## Context

Filings are selected by ticker in `ingestion/filing_targets.toml`, and tickers are
resolved to SEC CIKs via `company_tickers.json`.

During the first dry run, XOM returned no 10-K filings for FY2023–FY2025. Investigation
showed that the XOM ticker now resolves to **ExxonMobil Holdings Corp (CIK 0002115436)**,
an entity whose filings begin in July 2026. The historical 10-Ks were filed by
**Exxon Mobil Corp (CIK 0000034088)** and remain under that CIK.

The ticker lookup reflects who holds a ticker *today*; historical filings belong to
whoever filed them *at the time*.

## Decision

- The CIK is the identifier of record. It is stored on every row in `documents`.
- Tickers remain the human-friendly way to configure targets, but any ticker can be
  pinned to a specific CIK through `[cik_overrides]` in `filing_targets.toml`.
- The selection step reports missing (ticker, fiscal year) pairs rather than
  silently skipping them, and a dry run is run before any download.

## Consequences

- Corporate reorganisations, mergers and ticker changes are handled with one line of
  config, not a code change.
- Overrides are explicit and reviewable in Git.
- Overrides must be maintained by hand; a future improvement would be to detect a
  ticker whose current CIK has no filings in the requested period and warn automatically.