from retrieval.search import RRF_K, reciprocal_rank_fusion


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
