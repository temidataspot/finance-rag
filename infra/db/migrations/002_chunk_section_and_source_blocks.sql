-- 002: section filtering and traceability for chunks

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_id TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS source_block_start INTEGER;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS source_block_end INTEGER;

CREATE INDEX IF NOT EXISTS idx_chunks_version_section
    ON chunks (chunker_version, section_id);