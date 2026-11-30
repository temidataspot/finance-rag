# ADR 0004: Local embeddings and hybrid retrieval with Reciprocal Rank Fusion

**Status:** Accepted
**Date:** 2026-11-30

## Context

Retrieval must find the right chunk among ~8,450 (layout_v1) across 8 companies × 3 years.
Questions mix meaning ("how much did Apple sell?") and exact terms ("CET1", line items).
Reviewers should be able to reproduce results without paid API keys.

## Decision

**Embeddings**
- `BAAI/bge-small-en-v1.5` (384-d, MIT licence) via sentence-transformers on CPU; queries use
  the model card's retrieval instruction prefix, documents do not. Vectors are normalised.
- Stored in a separate `chunk_embeddings` table keyed by (chunk_id, embedding_model), so models
  can be compared side by side; the column is dimensionless `vector`, with one partial HNSW
  index per model (`(embedding::vector(384)) vector_cosine_ops WHERE embedding_model = ...`).
- Models sit behind an `Embedder` protocol; adding an API model is one class.

**Retrieval**
- Vector search (cosine, HNSW) and keyword search (Postgres full-text, `ts_rank_cd`, query
  words OR-ed so partial matches rank) run in parallel, fused with Reciprocal Rank Fusion
  (k = 60). RRF uses ranks only, avoiding incomparable score scales.
- Filters by company, fiscal year and section. pgvector 0.8 iterative scans keep the HNSW scan
  going until enough rows pass the filters.
- Model id and dimension are SQL literals so queries match the partial index exactly.
- Modes `hybrid`, `vector`, `keyword` exist for ablation experiments.

## Results / observations

- Embedding throughput on the dev CPU: ~4 chunks/s (layout_v1: ~36 min, one-off, cached).
- **15.1% of layout_v1 chunks exceed bge-small's 512-token input limit** and are embedded on
  their first 512 tokens (mostly large tables; caption and header come first). Full text is
  still stored and given to the LLM.
- Spot checks: filtered queries surface the answer-bearing table in the top 5. Unfiltered
  queries find the right company but mix fiscal years, because each 10-K discusses the prior
  year as comparison. Table footnotes sometimes start the following text chunk.

## Known limitations / candidate experiments

- `ts_rank_cd` is a keyword-match score, not true BM25.
- Automatic company/year extraction from the question, applied as filters (Experiment 4).
- A reranker over the fused top candidates (Experiment 3).
- An embedding model with a longer input limit, to remove truncation.
- Keep table footnotes with their table (chunker layout_v2).