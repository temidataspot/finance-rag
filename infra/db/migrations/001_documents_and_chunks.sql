-- 001: document registry and text chunks
-- Embeddings live in a separate table (added later) so we can compare embedding models side by side.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per filing we ingest. This is the "document registry".
CREATE TABLE IF NOT EXISTS documents (
    document_id       BIGSERIAL PRIMARY KEY,
    company_ticker    TEXT        NOT NULL,
    company_name      TEXT        NOT NULL,
    cik               TEXT        NOT NULL,            -- SEC company identifier
    form_type         TEXT        NOT NULL,            -- e.g. '10-K'
    fiscal_year       INTEGER     NOT NULL,
    filing_date       DATE        NOT NULL,
    accession_number  TEXT        NOT NULL UNIQUE,     -- SEC's unique ID for this filing
    source_url        TEXT        NOT NULL,
    raw_file_path     TEXT        NOT NULL,            -- where the downloaded file sits in data/raw
    content_sha256    TEXT        NOT NULL,            -- hash of the file, to detect changes
    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_company_year
    ON documents (company_ticker, fiscal_year);

-- One row per chunk of text cut from a document.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id          BIGSERIAL PRIMARY KEY,
    document_id       BIGINT      NOT NULL REFERENCES documents (document_id) ON DELETE CASCADE,
    chunker_version   TEXT        NOT NULL,            -- e.g. 'fixed_v1', 'layout_v1'
    chunk_index       INTEGER     NOT NULL,            -- position within the document
    chunk_type        TEXT        NOT NULL CHECK (chunk_type IN ('text', 'table')),
    section_title     TEXT,
    page_number       INTEGER,
    chunk_text        TEXT        NOT NULL,
    token_count       INTEGER     NOT NULL,
    search_vector     TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunker_version, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document
    ON chunks (document_id);

CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
    ON chunks USING GIN (search_vector);