# finance-rag

![CI](https://github.com/temidataspot/finance-rag/actions/workflows/ci.yml/badge.svg)

**Question answering over SEC 10-K filings, built and measured like a production system.**

A retrieval-augmented generation (RAG) pipeline over 24 annual reports (8 companies × fiscal
years 2023–2025) that answers financial questions with cited sources, refuses when the filings
don't contain the answer, and corrects false premises — with an evaluation harness that
measures every design decision instead of assuming it.

> **Headline:** a golden set of 24 human-verified questions took the system from **18/24 to
> 21/24** through three diagnosed retrieval changes, while cutting prompt tokens by ~25%.
> All 3 unanswerable questions are refused, with 0 invalid citations across every run.

**[Explore every question, answer and source →](https://temidataspot.github.io/finance-rag/)**

---

## Results

### End-to-end (generation) runs

Golden set v1 · `layout_v1` chunks · ideal company/year filters · `gpt-oss-120b` · prompt `answer_v1`

| Configuration | Correct | Mean evidence recall | Prompt tokens (24 q) |
|---|---|---|---|
| Hybrid retrieval, top 8 | 18/24 | 0.69 | 100,591 |
| Vector retrieval, top 8 | 20/24 | 0.833 | 74,725 |
| Hybrid, top 16 (token-budgeted) | 21/24 | 0.81 | 124,368 |
| **Vector, top 8, per-company search** | **21/24** | **0.857** | **74,610** |

By question type (final configuration): lookup 7/7 · multi-year 2/2 · calculation 3/3 ·
unanswerable 3/3 · table 3/4 · false premise 2/3 · cross-company 1/2.

### Chunking × retrieval (retrieval-only eval, no LLM calls)

| Configuration | Mean recall | All evidence found | Avg context tokens |
|---|---|---|---|
| fixed_v1 + hybrid | 0.762 | 15/21 | 4,041 |
| fixed_v1 + vector | 0.714 | 14/21 | 4,044 |
| layout_v1 + hybrid | 0.69 | 14/21 | 3,690 |
| **layout_v1 + vector** | **0.857** | **18/21** | **2,764** |

Layout-aware chunking with vector search finds the most evidence using 32% less context.
Keyword search *helps* fixed-size chunks but *hurts* layout chunks: once tables are their own
chunks they are keyword-poor, so keyword ranking demotes them. The right retrieval method
depends on the chunking.

**Reading these numbers honestly:** with 24 questions, one question is ~4%, so differences of
1–2 questions are within noise. Decisions were based on a diagnosed mechanism plus recall,
not on the headline score alone (see [ADR 0006](docs/adr/0006-retrieval-configuration-chosen-by-eval.md)).
For `fixed_v1`, recall may flatter it: a chunk can contain a number without the row label or
year header that give it meaning.

### Evaluation explorer

The [explorer page](https://temidataspot.github.io/finance-rag/) shows, for every golden
question, the model's answer with clickable citations, the human-verified expected answer, the
scores, its result in each of the four runs, and the eight sources the model was given — with
the evidence highlighted inside them. It opens on the most instructive failure (q0024).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[SEC EDGAR<br/>24 x 10-K filings] --> B[Downloader<br/>hash registry]
        B --> C[HTML parser<br/>sections + tables]
        C --> D[Chunkers<br/>fixed_v1 / layout_v1]
        D --> E[Local embeddings<br/>bge-small-en-v1.5]
    end
    D --> F[(Postgres + pgvector)]
    E --> F
    Q[Question] --> R[Retrieval<br/>vector, per-company, filters]
    F --> R
    R --> P[Prompt answer_v1<br/>token budget]
    P --> G[Groq<br/>gpt-oss-120b]
    G --> V[Code checks<br/>citations, refusal]
    V --> ANS[Cited answer]
    subgraph Evaluation
        GS[Golden set v1<br/>24 questions] --> EV[Eval harness]
        EV --> GATE[Threshold gate]
        EV --> SITE[Explorer page]
    end
```

| Layer | Implementation |
|---|---|
| Data | SEC EDGAR 10-Ks, rate-limited client with retries and pagination; idempotent, hash-checked downloads |
| Parsing | Custom BeautifulSoup parser: hidden-XBRL removal, 10-K Item tagging (incl. wrapper filings), tables → Markdown |
| Chunking | `layout_v1`: section-bounded, tables kept whole or split by rows with headers repeated, context line per chunk |
| Storage | Postgres 17 + pgvector; versioned SQL migrations; one table per concern (documents, chunks, embeddings) |
| Embeddings | `BAAI/bge-small-en-v1.5`, local CPU, partial HNSW index per model |
| Retrieval | Vector search (default), hybrid with Reciprocal Rank Fusion available; per-company search; company/year/section filters |
| Generation | Groq `openai/gpt-oss-120b`, temperature 0, versioned prompt, 4,800-token source budget |
| Evaluation | Golden set, code-based scoring, retrieval-only eval, threshold gate, explorer page; GitHub Actions CI |

---

## What makes it production-grade

Most of the engineering went into problems that only appear with real data. Each is
documented in an ADR.

- **Tickers aren't identifiers.** `XOM` now resolves to a new holding company with no
  historical filings; the pipeline pins CIKs instead ([ADR 0001](docs/adr/0001-identify-companies-by-cik.md)).
- **Financial tables lie about their structure.** Cells are split across `$` | `1,234` | `)`,
  and JPMorgan's body grid is offset from its header grid. Aligning by value order (not grid
  position), handling rowspan, multi-level headers and footnote markers took JPMorgan from 55%
  to 83% of tables aligned; **82% across all 2,376 tables**. Tables that still can't be aligned
  carry a visible warning so the model can hedge ([ADR 0002](docs/adr/0002-custom-html-parser-for-10k-filings.md)).
- **Some 10-Ks are wrappers.** JPMorgan and ExxonMobil put MD&A and financial statements in an
  appended annual report; the parser maps those headings back to Items 7 and 8.
- **Naive chunking splits 68.5% of tables** across chunks and mixes Items in 5.7% of chunks;
  layout-aware chunking splits only oversized tables, with headers repeated
  ([ADR 0003](docs/adr/0003-layout-aware-chunking-with-context-lines.md)).
- **Retrieval decisions were made by measurement.** A retrieval debugger showed keyword search
  burying answer tables (Walmart's revenue table: vector rank 3, fused rank 20)
  ([ADR 0004](docs/adr/0004-local-embeddings-and-hybrid-retrieval.md),
  [ADR 0006](docs/adr/0006-retrieval-configuration-chosen-by-eval.md)).
- **Outputs are checked with code, not trusted.** Citations are parsed and mapped to chunks
  (including the `【S8】` brackets gpt-oss emits), refusals use a fixed marker, and citations to
  non-existent sources are counted ([ADR 0005](docs/adr/0005-grounded-generation-with-groq.md)).
- **Provider limits shape the design.** A per-request token budget prevents HTTP 413s, and
  retries fail fast on long waits after a run silently slept 10+ hours on a daily-limit
  `Retry-After`.
- **Failures are written up.** A transaction bug that rolled back "committed" batches is
  documented in a [postmortem](docs/postmortems/2026-11-30-embedding-batches-rolled-back.md).

---

## Evaluation

**Golden set** (`evals/golden/v1.jsonl`): 24 human-verified questions across 7 types —
lookup, table, multi-year, calculation, cross-company, unanswerable, false premise. Each has
expected numeric values with units and tolerances, and evidence stored as exact text snippets
(not chunk IDs), so one golden set works across every chunker. A validator checks every
snippet exists in the named filing.

**Scoring layers**

| Layer | Scored by |
|---|---|
| Evidence recall: did the answer-bearing chunks come back? | Code |
| Numbers: are expected values in the answer, within tolerance? | Code (handles "$391,035 million", "$391.0 billion", "2 %") |
| Behaviour: refused / answered when expected? | Code (refusal marker) |
| Citations: do cited chunks contain the evidence? Any invalid citations? | Code |

Premise correction is not yet judged automatically: a model that goes along with a false
premise passes the refusal check and is only caught by the missing number (see q0024).

**Gate** (`evals/thresholds.json`): ≥ 20/24 correct, recall ≥ 0.8, **all unanswerable
questions refused**, 0 invalid citations, 0 errors.

**CI** runs lint, formatting and 55 tests (including Postgres + pgvector integration tests) on
every push. The full LLM eval runs on demand, because it spends ~75,000 tokens of a daily quota;
the retrieval-only eval is free and fast.

---

## Quick start

**Needs:** Python 3.11+, Docker. Retrieval, search and the retrieval eval need **no API keys**.
Generating answers needs a free [Groq](https://console.groq.com) key.

Run every command from the **project root**.

```bash
git clone https://github.com/temidataspot/finance-rag.git
cd finance-rag
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # Windows: Copy-Item .env.example .env
```

Edit `.env`: set `EDGAR_USER_AGENT` to your name and email (the SEC requires it), and add
`GROQ_API_KEY` if you want generated answers.

```bash
docker compose up -d
```

Apply the migrations — **macOS/Linux:**

```bash
for migration_file in infra/db/migrations/*.sql; do
  docker exec -i finance_rag_postgres psql -U rag_user -d finance_rag -v ON_ERROR_STOP=1 < "$migration_file"
done
```

**Windows PowerShell:**

```powershell
Get-ChildItem infra\db\migrations\*.sql | Sort-Object Name | ForEach-Object {
  Get-Content -Raw $_.FullName | docker exec -i finance_rag_postgres psql -U rag_user -d finance_rag -v ON_ERROR_STOP=1
}
```

Build the index (embedding takes a while on CPU; it is resumable):

```bash
python -m ingestion.download_filings
python -m ingestion.parse_all_filings
python -m ingestion.chunk_all_filings
python -m retrieval.embed_chunks
```

Use it:

```bash
python -m retrieval.search "What were Apple's total net sales?" --company AAPL --year 2024
python -m generation.answer_question "What were Apple's net sales?" --company AAPL --year 2024
python -m evals.run_retrieval_eval                          # free, no LLM calls
python -m evals.run_eval --run-name my_run                  # needs GROQ_API_KEY
python -m evals.check_thresholds                            # gate the latest run
python -m evals.export_site_data                            # refresh docs/site-data.json
pytest -v
```

To preview the explorer page locally, run `python -m http.server 8000` from the `docs/`
folder and open http://localhost:8000.

---

## Repository layout

```
core/          settings, database connection
ingestion/     EDGAR client, downloader, HTML parser, table converter, chunkers
retrieval/     embedders, embedding job, vector/hybrid search
generation/    Groq client, prompt, answer pipeline
evals/         golden set, schema, validator, scoring, eval runners, gate, debug tools, site export
infra/db/      versioned SQL migrations
docs/          explorer page (GitHub Pages), ADRs, postmortems
tests/         unit + integration tests
```

## Decisions

1. [Identify companies by CIK, not ticker](docs/adr/0001-identify-companies-by-cik.md)
2. [Custom HTML parser with measured table alignment](docs/adr/0002-custom-html-parser-for-10k-filings.md)
3. [Layout-aware chunking with context lines](docs/adr/0003-layout-aware-chunking-with-context-lines.md)
4. [Local embeddings and hybrid retrieval](docs/adr/0004-local-embeddings-and-hybrid-retrieval.md)
5. [Grounded generation on Groq](docs/adr/0005-grounded-generation-with-groq.md)
6. [Retrieval configuration chosen by evaluation](docs/adr/0006-retrieval-configuration-chosen-by-eval.md)

Postmortem: [embedding batches rolled back on interruption](docs/postmortems/2026-11-30-embedding-batches-rolled-back.md)

---

## Limitations and next steps

**Known limitations**
- The golden set is small (24 questions), so results carry noise of about ±1–2 questions.
- Remaining failures have diagnosed causes: answer tables ranking just below the cut-off
  (q0021, q0022) and a false premise steering retrieval away from the facts (q0024). In q0024
  the model **accepted the false premise** and explained a "net loss" Walmart never made; code
  scoring only catches this through the missing number, which is why a calibrated LLM judge is
  the first next step.
- 18% of tables are flagged as possibly misaligned (mostly sparse rows and uneven multi-level
  headers); 15.1% of chunks exceed the embedding model's 512-token input and are embedded on
  their first 512 tokens.
- Recorded latency excludes time spent waiting on provider rate limits.

**Next steps**
- A calibrated LLM judge for faithfulness and premise correction.
- LLM query rewriting into neutral search queries, for false premises.
- A reranker over the top ~30 candidates, aimed at table ranking.
- A full generation eval for `fixed_v1`, and automatic company/year extraction (vs ideal filters).
- Position-aware table alignment (parser `html_v2`) and keeping table footnotes with their tables.
- A live "ask a question" demo (e.g. a hosted API with rate limiting).

---

*Data: public SEC EDGAR filings. Built with Python, Postgres + pgvector, sentence-transformers
and Groq.*