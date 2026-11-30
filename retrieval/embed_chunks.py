"""Embed every chunk that has no embedding yet for the chosen model. Resumable.

Run from the project root:
    python -m retrieval.embed_chunks                              # all chunker versions
    python -m retrieval.embed_chunks --chunker-version layout_v1  # just one
"""

import argparse
import logging
import time

from core.database import get_db_connection
from ingestion.chunkers import FIXED_V1, LAYOUT_V1
from retrieval.embedders import BGE_SMALL_MODEL_ID, get_embedder

EMBEDDING_BATCH_SIZE = 256

PENDING_CHUNKS_SQL = """
    SELECT chunks.chunk_id, chunks.chunk_text
    FROM chunks
    WHERE chunks.chunker_version = ANY(%s)
      AND NOT EXISTS (
        SELECT 1 FROM chunk_embeddings
        WHERE chunk_embeddings.chunk_id = chunks.chunk_id
          AND chunk_embeddings.embedding_model = %s
      )
    ORDER BY chunks.chunk_id
"""

INSERT_EMBEDDING_SQL = """
    INSERT INTO chunk_embeddings (chunk_id, embedding_model, embedding)
    VALUES (%s, %s, %s)
    ON CONFLICT (chunk_id, embedding_model) DO NOTHING
"""

logger = logging.getLogger(__name__)


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "--chunker-version",
        action="append",
        choices=[FIXED_V1, LAYOUT_V1],
        help="embed only this chunker version (repeatable); default: all",
    )
    arguments = argument_parser.parse_args()
    chunker_versions = arguments.chunker_version or [FIXED_V1, LAYOUT_V1]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    embedder = get_embedder(BGE_SMALL_MODEL_ID)

    with get_db_connection() as db_connection:
        pending_chunks = db_connection.execute(
            PENDING_CHUNKS_SQL, (chunker_versions, embedder.model_id)
        ).fetchall()
        logger.info(
            "%d chunks to embed with %s (chunker versions: %s)",
            len(pending_chunks),
            embedder.model_id,
            ", ".join(chunker_versions),
        )

        truncated_chunk_count = 0
        embedding_start_time = time.monotonic()

        for batch_start in range(0, len(pending_chunks), EMBEDDING_BATCH_SIZE):
            chunk_batch = pending_chunks[batch_start : batch_start + EMBEDDING_BATCH_SIZE]
            batch_chunk_ids = [chunk_id for chunk_id, _ in chunk_batch]
            batch_chunk_texts = [chunk_text for _, chunk_text in chunk_batch]

            truncated_chunk_count += sum(
                1
                for chunk_text in batch_chunk_texts
                if embedder.count_model_tokens(chunk_text) > embedder.max_input_tokens
            )
            batch_embeddings = embedder.embed_documents(batch_chunk_texts)

            with db_connection.transaction():
                with db_connection.cursor() as db_cursor:
                    db_cursor.executemany(
                        INSERT_EMBEDDING_SQL,
                        [
                            (chunk_id, embedder.model_id, chunk_embedding)
                            for chunk_id, chunk_embedding in zip(
                                batch_chunk_ids, batch_embeddings, strict=True
                            )
                        ],
                    )

            embedded_so_far = batch_start + len(chunk_batch)
            elapsed_seconds = time.monotonic() - embedding_start_time
            chunks_per_second = embedded_so_far / elapsed_seconds
            remaining_seconds = (len(pending_chunks) - embedded_so_far) / chunks_per_second
            logger.info(
                "%5d / %d embedded  (%.0f chunks/s, ~%.0f min left)",
                embedded_so_far,
                len(pending_chunks),
                chunks_per_second,
                remaining_seconds / 60,
            )

    truncated_percentage = 100 * truncated_chunk_count / max(1, len(pending_chunks))
    logger.info(
        "Done. %d of %d chunks (%.1f%%) exceed the model's %d-token input limit "
        "(embedded on their first %d tokens; full text is still stored and shown to the LLM).",
        truncated_chunk_count,
        len(pending_chunks),
        truncated_percentage,
        embedder.max_input_tokens,
        embedder.max_input_tokens,
    )


if __name__ == "__main__":
    main()
