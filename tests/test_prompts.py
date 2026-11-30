from generation.prompts import INSUFFICIENT_EVIDENCE_MARKER, SYSTEM_PROMPT, build_user_message
from retrieval.search import RetrievedChunk


def make_retrieved_chunk(chunk_id: int, chunk_text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        company_ticker="AAPL",
        fiscal_year=2024,
        section_id="Item 8",
        chunk_type="table",
        chunk_text=chunk_text,
        vector_rank=1,
        keyword_rank=None,
        fused_score=0.03,
    )


def test_sources_are_numbered_in_retrieval_order():
    user_message = build_user_message(
        "What were Apple's total net sales?",
        [make_retrieved_chunk(11, "first chunk"), make_retrieved_chunk(22, "second chunk")],
    )
    assert user_message.index("[S1] AAPL FY2024") < user_message.index("first chunk")
    assert user_message.index("first chunk") < user_message.index("[S2] AAPL FY2024")
    assert user_message.rstrip().endswith("Question: What were Apple's total net sales?")


def test_empty_retrieval_is_stated_explicitly():
    user_message = build_user_message("Anything?", [])
    assert "(no sources found)" in user_message


def test_system_prompt_defines_refusal_marker():
    assert f'"{INSUFFICIENT_EVIDENCE_MARKER}:"' in SYSTEM_PROMPT
