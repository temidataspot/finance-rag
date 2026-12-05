"""Hybrid retrieval: vector search + keyword search, fused with Reciprocal Rank Fusion (RRF).

Try it from the project root:
    python -m retrieval.search "What were Apple's total net sales?" --company AAPL --year 2024
"""

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from psycopg import Connection, sql

from core.database import get_db_connection
from ingestion.chunkers import FIXED_V1, LAYOUT_V1
from retrieval.embedders import BGE_SMALL_MODEL_ID, get_embedder

RRF_K = 60  # standard RRF constant; dampens the advantage of the very top ranks
CANDIDATES_PER_RETRIEVER = 50
HNSW_EF_SEARCH = 100
RETRIEVAL_MODES = ("hybrid", "vector", "keyword")
# Chosen from the eval (ADR 0006): ties hybrid top-16 on quality at ~60% of the tokens.
DEFAULT_RETRIEVAL_MODE = "vector"

FILTER_CONDITIONS = """
    chunks.chunker_version = %(chunker_version)s
    AND (cardinality(%(company_tickers)s::text[]) = 0
         OR documents.company_ticker = ANY(%(company_tickers)s::text[]))
    AND (cardinality(%(fiscal_years)s::int[]) = 0
         OR documents.fiscal_year = ANY(%(fiscal_years)s::int[]))
    AND (cardinality(%(section_ids)s::text[]) = 0
         OR chunks.section_id = ANY(%(section_ids)s::text[]))
"""

VECTOR_SEARCH_SQL = sql.SQL(
    """
    SELECT chunks.chunk_id,
           chunk_embeddings.embedding::vector({dimensions})
               <=> %(query_embedding)s::vector({dimensions}) AS cosine_distance
    FROM chunk_embeddings
    JOIN chunks ON chunks.chunk_id = chunk_embeddings.chunk_id
    JOIN documents ON documents.document_id = chunks.document_id
    WHERE chunk_embeddings.embedding_model = {embedding_model}
      AND {filter_conditions}
    ORDER BY cosine_distance
    LIMIT %(candidate_limit)s
    """
)

KEYWORD_SEARCH_SQL = sql.SQL(
    """
    WITH keyword_query AS (
        -- plainto_tsquery ANDs every word; swap to OR so partial matches still rank
        SELECT to_tsquery(
            'english', replace(plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | ')
        ) AS ts_query
    )
    SELECT chunks.chunk_id,
           ts_rank_cd(chunks.search_vector, keyword_query.ts_query) AS keyword_score
    FROM chunks
    JOIN documents ON documents.document_id = chunks.document_id
    CROSS JOIN keyword_query
    WHERE chunks.search_vector @@ keyword_query.ts_query
      AND {filter_conditions}
    ORDER BY keyword_score DESC
    LIMIT %(candidate_limit)s
    """
)

CHUNK_DETAILS_SQL = """
    SELECT chunks.chunk_id, documents.company_ticker, documents.fiscal_year,
           chunks.section_id, chunks.chunk_type, chunks.chunk_text
    FROM chunks
    JOIN documents ON documents.document_id = chunks.document_id
    WHERE chunks.chunk_id = ANY(%s)
"""


@dataclass(frozen=True)
class RetrievalFilters:
    company_tickers: tuple[str, ...] = ()
    fiscal_years: tuple[int, ...] = ()
    section_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    company_ticker: str
    fiscal_year: int
    section_id: str
    chunk_type: str
    chunk_text: str
    vector_rank: int | None
    keyword_rank: int | None
    fused_score: float


def _query_parameters(
    filters: RetrievalFilters, chunker_version: str, candidate_limit: int
) -> dict[str, object]:
    return {
        "chunker_version": chunker_version,
        "company_tickers": [ticker.upper() for ticker in filters.company_tickers],
        "fiscal_years": list(filters.fiscal_years),
        "section_ids": list(filters.section_ids),
        "candidate_limit": candidate_limit,
    }


def _vector_ranked_chunk_ids(
    db_connection: Connection,
    query_embedding: np.ndarray,
    embedding_model: str,
    dimensions: int,
    query_parameters: dict[str, object],
) -> list[int]:
    vector_search_query = VECTOR_SEARCH_SQL.format(
        dimensions=sql.Literal(dimensions),
        embedding_model=sql.Literal(embedding_model),
        filter_conditions=sql.SQL(FILTER_CONDITIONS),
    )
    with db_connection.transaction():
        # Keep scanning the HNSW graph until enough rows pass the filters (pgvector >= 0.8).
        db_connection.execute(
            sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(HNSW_EF_SEARCH))
        )
        db_connection.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        vector_rows = db_connection.execute(
            vector_search_query, {**query_parameters, "query_embedding": query_embedding}
        ).fetchall()
    # relaxed_order can return rows slightly out of order, so sort by distance ourselves.
    return [chunk_id for chunk_id, _ in sorted(vector_rows, key=lambda vector_row: vector_row[1])]


def _keyword_ranked_chunk_ids(
    db_connection: Connection, query_text: str, query_parameters: dict[str, object]
) -> list[int]:
    keyword_search_query = KEYWORD_SEARCH_SQL.format(filter_conditions=sql.SQL(FILTER_CONDITIONS))
    keyword_rows = db_connection.execute(
        keyword_search_query, {**query_parameters, "query_text": query_text}
    ).fetchall()
    return [chunk_id for chunk_id, _ in keyword_rows]


def reciprocal_rank_fusion(
    *ranked_chunk_id_lists: list[int], rrf_k: int = RRF_K
) -> dict[int, float]:
    """Sum 1 / (rrf_k + rank) across ranked lists. Uses ranks only, so scales never clash."""
    fused_scores: dict[int, float] = defaultdict(float)
    for ranked_chunk_ids in ranked_chunk_id_lists:
        for rank, chunk_id in enumerate(ranked_chunk_ids, start=1):
            fused_scores[chunk_id] += 1 / (rrf_k + rank)
    return dict(fused_scores)


def interleave_ranked_lists(
    ranked_lists: list[list[RetrievedChunk]], limit: int
) -> list[RetrievedChunk]:
    """Take #1 from each list, then #2 from each, ... so every list keeps its best results."""
    interleaved_chunks: list[RetrievedChunk] = []
    longest_list_length = max((len(ranked_list) for ranked_list in ranked_lists), default=0)
    for rank_position in range(longest_list_length):
        for ranked_list in ranked_lists:
            if rank_position < len(ranked_list):
                interleaved_chunks.append(ranked_list[rank_position])
    return interleaved_chunks[:limit]


def search(
    query_text: str,
    filters: RetrievalFilters = RetrievalFilters(),
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    chunker_version: str = LAYOUT_V1,
    embedding_model: str = BGE_SMALL_MODEL_ID,
    top_k: int = 8,
) -> list[RetrievedChunk]:
    if len(filters.company_tickers) > 1:
        # One search per company, then interleave, so no company is crowded out (ADR 0006).
        per_company_top_k = math.ceil(top_k / len(filters.company_tickers))
        per_company_results = [
            search(
                query_text,
                replace(filters, company_tickers=(company_ticker,)),
                retrieval_mode=retrieval_mode,
                chunker_version=chunker_version,
                embedding_model=embedding_model,
                top_k=per_company_top_k,
            )
            for company_ticker in filters.company_tickers
        ]
        return interleave_ranked_lists(per_company_results, top_k)
    if retrieval_mode not in RETRIEVAL_MODES:
        raise ValueError(f"retrieval_mode must be one of {RETRIEVAL_MODES}")

    query_parameters = _query_parameters(filters, chunker_version, CANDIDATES_PER_RETRIEVER)
    vector_ranked_ids: list[int] = []
    keyword_ranked_ids: list[int] = []

    with get_db_connection() as db_connection:
        if retrieval_mode in ("hybrid", "vector"):
            embedder = get_embedder(embedding_model)
            vector_ranked_ids = _vector_ranked_chunk_ids(
                db_connection,
                embedder.embed_query(query_text),
                embedder.model_id,
                embedder.dimensions,
                query_parameters,
            )
        if retrieval_mode in ("hybrid", "keyword"):
            keyword_ranked_ids = _keyword_ranked_chunk_ids(
                db_connection, query_text, query_parameters
            )

        vector_rank_by_id = {
            chunk_id: rank for rank, chunk_id in enumerate(vector_ranked_ids, start=1)
        }
        keyword_rank_by_id = {
            chunk_id: rank for rank, chunk_id in enumerate(keyword_ranked_ids, start=1)
        }
        fused_scores = reciprocal_rank_fusion(vector_ranked_ids, keyword_ranked_ids)

        top_chunk_ids = sorted(
            fused_scores, key=lambda chunk_id: fused_scores[chunk_id], reverse=True
        )[:top_k]
        detail_rows = db_connection.execute(CHUNK_DETAILS_SQL, (top_chunk_ids,)).fetchall()

    details_by_id = {detail_row[0]: detail_row for detail_row in detail_rows}
    return [
        RetrievedChunk(
            chunk_id=chunk_id,
            company_ticker=details_by_id[chunk_id][1],
            fiscal_year=details_by_id[chunk_id][2],
            section_id=details_by_id[chunk_id][3],
            chunk_type=details_by_id[chunk_id][4],
            chunk_text=details_by_id[chunk_id][5],
            vector_rank=vector_rank_by_id.get(chunk_id),
            keyword_rank=keyword_rank_by_id.get(chunk_id),
            fused_score=fused_scores[chunk_id],
        )
        for chunk_id in top_chunk_ids
    ]


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("query_text")
    argument_parser.add_argument("--company", action="append", default=[])
    argument_parser.add_argument("--year", action="append", type=int, default=[])
    argument_parser.add_argument("--section", action="append", default=[])
    argument_parser.add_argument("--mode", choices=RETRIEVAL_MODES, default=DEFAULT_RETRIEVAL_MODE)
    argument_parser.add_argument(
        "--chunker-version", choices=[FIXED_V1, LAYOUT_V1], default=LAYOUT_V1
    )
    argument_parser.add_argument("--top-k", type=int, default=5)
    arguments = argument_parser.parse_args()

    retrieved_chunks = search(
        arguments.query_text,
        RetrievalFilters(
            company_tickers=tuple(arguments.company),
            fiscal_years=tuple(arguments.year),
            section_ids=tuple(arguments.section),
        ),
        retrieval_mode=arguments.mode,
        chunker_version=arguments.chunker_version,
        top_k=arguments.top_k,
    )

    for result_position, retrieved_chunk in enumerate(retrieved_chunks, start=1):
        body_preview = " ".join(retrieved_chunk.chunk_text.split("\n\n", 1)[-1].split())[:220]
        print(
            f"\n#{result_position}  score={retrieved_chunk.fused_score:.4f}  "
            f"vector_rank={retrieved_chunk.vector_rank}  "
            f"keyword_rank={retrieved_chunk.keyword_rank}\n"
            f"    {retrieved_chunk.company_ticker} FY{retrieved_chunk.fiscal_year}  "
            f"{retrieved_chunk.section_id}  [{retrieved_chunk.chunk_type}]\n"
            f"    {body_preview}"
        )


if __name__ == "__main__":
    main()
