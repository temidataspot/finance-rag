# ADR 0006: Retrieval configuration chosen by evaluation

**Status:** Accepted
**Date:** 2026-12-05

## Context

The first full evaluation (golden set v1, 24 questions, layout_v1 chunks, ideal filters)
scored 18/24 with hybrid retrieval (top 8). Every failure had low evidence recall.
A retrieval debugger (`evals/debug_retrieval.py`) showed why: keyword search ranks
narrative MD&A text above the tables that hold the answer, and RRF demotes chunks that
only one retriever finds — e.g. Walmart's revenue table was vector rank 3 but fused #20.

## Runs (golden v1, layout_v1, ideal filters, gpt-oss-120b, prompt answer_v1)

| Configuration | code_correct | mean evidence recall | prompt tokens |
|---|---|---|---|
| Hybrid, top 8 | 18/24 | 0.69 | 100,591 |
| Vector, top 8 | 20/24 | 0.833 | 74,725 |
| Hybrid, top 16 (token-budgeted) | 21/24 | 0.81 | 124,368 |
| **Vector, top 8, per-company search** | **21/24** | **0.857** | **74,610** |

## Decision

- **Default retrieval mode: vector.** Hybrid top-16 tied on quality (within one question)
  but used ~65% more tokens and, under Groq's free-tier per-minute limit, took ~4× longer.
  When quality ties, choose the cheaper, simpler option. Hybrid and keyword modes remain
  available for experiments.
- **Per-company search:** when a question names several companies, search each separately
  with an equal share of top-k and interleave results, so one company cannot crowd out the
  other (fixed q0012, where 7 of 8 chunks were JPMorgan).
- **Context token budget:** sources are trimmed to 4,800 tokens, keeping the best-ranked
  chunks. On the free tier each request counts prompt + max completion tokens against an
  8,000 tokens/minute limit; top-16 without a budget failed with HTTP 413.
- **Retry policy:** waits are logged; a provider wait above 90 s (e.g. a daily token limit)
  fails fast instead of sleeping. A run that silently slept for 10+ hours on a daily-limit
  `Retry-After` motivated this.

## Deliberately stopped tuning

Each change above was measured on the same 24 questions. Continuing to tune until all 24
pass would overfit the test set. Remaining failures have diagnosed causes and are recorded
as limitations instead:

- **q0021, q0022:** the answer-bearing table ranks just below the cut-off (table ranking).
- **q0024:** a false premise ("net loss") steers vector search toward loss-related text,
  away from the income statement that disproves it.

## Caveats

- With 24 questions, one question is ~4%; differences of 1–2 questions are within noise.
  Decisions above also rest on the diagnosed mechanism and on recall, not the score alone.
- Recorded latency measures the successful request only; time spent waiting on rate
  limits is excluded.

## Candidate next steps

A reranker over the top ~30 candidates; LLM query rewriting (neutral search queries, for
false premises); a true BM25 keyword ranker; weighted RRF.