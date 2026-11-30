# Postmortem: embedding batches rolled back on interruption

**Date:** 2026-11-30 · **Impact:** ~9 minutes of compute lost (2,048 embeddings); no data corruption.

## What happened

`embed_chunks` was designed to commit every 256-chunk batch so an interrupted run could resume.
After an interrupted first run, the restart reported all chunks still pending: none of the
2,048 "committed" embeddings had been saved.

## Root cause

`get_db_connection()` opened psycopg connections in the default (non-autocommit) mode. The
script's first statement (selecting pending chunks) ran outside an explicit transaction, so it
implicitly opened one that stayed open for the whole run. Each later
`with connection.transaction():` block therefore became a **savepoint** inside that outer
transaction, not a real commit. When the run was interrupted, the connection closed with an
error and the outer transaction — including every batch — was rolled back.

`chunk_all_filings` had the same latent bug: its per-filing "atomic replace" only committed
at the end of the whole run.

## Fix

Connections are now opened with `autocommit=True`. Single statements commit immediately;
`connection.transaction()` blocks are real transactions. Every transaction boundary is now
explicit in the code.

## How it was caught / how we verify

Caught by testing the resumability claim (interrupt, then restart) rather than assuming it.
Verified by querying the committed embedding count from a second session while a run was in
progress: it grew batch by batch instead of staying at zero.

## Lessons

- Claims like "resumable" or "atomic" need a test that actually interrupts the process.
- Prefer explicit transaction boundaries (autocommit + transaction blocks) in batch jobs.