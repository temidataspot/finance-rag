from retrieval.search import RRF_K, RetrievedChunk, interleave_ranked_lists, reciprocal_rank_fusion


def test_chunk_found_by_both_retrievers_beats_top_of_one():
    vector_ranked_ids = [101, 202, 303]
    keyword_ranked_ids = [202, 404]
    fused_scores = reciprocal_rank_fusion(vector_ranked_ids, keyword_ranked_ids)

    best_chunk_id = max(fused_scores, key=lambda chunk_id: fused_scores[chunk_id])
    assert best_chunk_id == 202  # rank 2 + rank 1 beats rank 1 in only one list


def test_scores_use_ranks_not_raw_values():
    fused_scores = reciprocal_rank_fusion([7, 8])
    assert fused_scores[7] == 1 / (RRF_K + 1)
    assert fused_scores[8] == 1 / (RRF_K + 2)


def test_empty_lists_give_no_scores():
    assert reciprocal_rank_fusion([], []) == {}


def make_ranked_chunk(chunk_id: int, company_ticker: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        company_ticker=company_ticker,
        fiscal_year=2024,
        section_id="Item 8",
        chunk_type="table",
        chunk_text="",
        vector_rank=None,
        keyword_rank=None,
        fused_score=0.0,
    )


def test_interleaving_alternates_companies():
    apple_results = [make_ranked_chunk(1, "AAPL"), make_ranked_chunk(2, "AAPL")]
    jpm_results = [make_ranked_chunk(3, "JPM"), make_ranked_chunk(4, "JPM")]
    interleaved_chunks = interleave_ranked_lists([apple_results, jpm_results], limit=4)
    assert [chunk.chunk_id for chunk in interleaved_chunks] == [1, 3, 2, 4]


def test_interleaving_respects_limit_and_uneven_lists():
    apple_results = [make_ranked_chunk(1, "AAPL")]
    jpm_results = [make_ranked_chunk(3, "JPM"), make_ranked_chunk(4, "JPM")]
    interleaved_chunks = interleave_ranked_lists([apple_results, jpm_results], limit=2)
    assert [chunk.chunk_id for chunk in interleaved_chunks] == [1, 3]
