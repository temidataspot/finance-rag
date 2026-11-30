-- 003: chunk embeddings, one row per (chunk, embedding model).
-- The column is dimensionless `vector` so models of different sizes (e.g. 384-d local,
-- 1536-d API) can coexist. Each model gets its own partial HNSW index with a fixed-size cast;
-- queries must use the same cast and WHERE clause for the index to be used.

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id         BIGINT      NOT NULL REFERENCES chunks (chunk_id) ON DELETE CASCADE,
    embedding_model  TEXT        NOT NULL,
    embedding        VECTOR      NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_id, embedding_model)
);

CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_bge_small_hnsw
    ON chunk_embeddings
    USING hnsw ((embedding::vector(384)) vector_cosine_ops)
    WHERE embedding_model = 'BAAI/bge-small-en-v1.5';