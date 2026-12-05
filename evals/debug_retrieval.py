"""Explain one golden question's retrieval: where did its evidence rank, and what came back instead?

Run from the project root:
    python -m evals.debug_retrieval q0017
"""

import argparse
import json
from pathlib import Path

from core.database import get_db_connection
from evals.golden_schema import load_golden_questions
from evals.run_eval import DEFAULT_GOLDEN_PATH, REPORTS_DIRECTORY
from ingestion.chunkers import FIXED_V1, LAYOUT_V1
from ingestion.table_to_markdown import normalize_whitespace
from retrieval.search import RetrievalFilters, search

DEEP_TOP_K = 50
USED_TOP_K = 8

EVIDENCE_CHUNKS_SQL = r"""
    SELECT chunks.chunk_id, chunks.section_id, chunks.chunk_type
    FROM chunks
    JOIN documents ON documents.document_id = chunks.document_id
    WHERE chunks.chunker_version = %s
      AND documents.company_ticker = %s
      AND documents.fiscal_year = %s
      AND strpos(regexp_replace(chunks.chunk_text, '\s+', ' ', 'g'), %s) > 0
    ORDER BY chunks.chunk_id
"""


def body_preview(chunk_text: str, length: int = 140) -> str:
    """Chunk text without its context line, on one line."""
    return " ".join(chunk_text.split("\n\n", 1)[-1].split())[:length]


def print_last_answer(question_id: str) -> None:
    run_directories = sorted(REPORTS_DIRECTORY.glob("*/results.jsonl"))
    if not run_directories:
        return
    latest_results_path = run_directories[-1]
    for result_line in latest_results_path.read_text(encoding="utf-8").splitlines():
        question_result = json.loads(result_line)
        if question_result["question_id"] == question_id:
            print(f"\nLast answer ({latest_results_path.parent.name}):")
            print(f"  {question_result['answer_text']}")
            print(f"  scores: {question_result['scores']}")
            return


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("question_id")
    argument_parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    argument_parser.add_argument(
        "--chunker-version", choices=[FIXED_V1, LAYOUT_V1], default=LAYOUT_V1
    )
    arguments = argument_parser.parse_args()

    golden_questions_by_id = {
        golden_question.question_id: golden_question
        for golden_question in load_golden_questions(arguments.golden)
    }
    golden_question = golden_questions_by_id[arguments.question_id]
    print(
        f"{golden_question.question_id} [{golden_question.question_type}]{golden_question.question}"
    )
    print(f"expected: {golden_question.expected_answer}")
    print_last_answer(golden_question.question_id)

    deep_results = search(
        golden_question.question,
        RetrievalFilters(
            company_tickers=tuple(golden_question.company_tickers),
            fiscal_years=tuple(golden_question.fiscal_years),
        ),
        chunker_version=arguments.chunker_version,
        top_k=DEEP_TOP_K,
    )
    position_by_chunk_id = {
        retrieved_chunk.chunk_id: (fused_position, retrieved_chunk)
        for fused_position, retrieved_chunk in enumerate(deep_results, start=1)
    }

    with get_db_connection() as db_connection:
        for evidence in golden_question.evidence:
            evidence_chunk_rows = db_connection.execute(
                EVIDENCE_CHUNKS_SQL,
                (
                    arguments.chunker_version,
                    evidence.company_ticker.upper(),
                    evidence.fiscal_year,
                    normalize_whitespace(evidence.evidence_text),
                ),
            ).fetchall()
            print(
                f"\nEvidence {evidence.evidence_text!r} ({evidence.company_ticker} "
                f"FY{evidence.fiscal_year}): in {len(evidence_chunk_rows)} chunk(s)"
            )
            for chunk_id, section_id, chunk_type in evidence_chunk_rows[:6]:
                if chunk_id in position_by_chunk_id:
                    fused_position, ranked_chunk = position_by_chunk_id[chunk_id]
                    used_marker = "USED" if fused_position <= USED_TOP_K else "missed"
                    rank_description = (
                        f"fused #{fused_position} ({used_marker}) · vector "
                        f"{ranked_chunk.vector_rank} · keyword {ranked_chunk.keyword_rank}"
                    )
                else:
                    rank_description = f"not in top {DEEP_TOP_K}"
                print(f"  chunk {chunk_id} {section_id} [{chunk_type}] -> {rank_description}")

    print(f"\nTop {USED_TOP_K} actually given to the model:")
    for fused_position, retrieved_chunk in enumerate(deep_results[:USED_TOP_K], start=1):
        print(
            f"  #{fused_position} {retrieved_chunk.company_ticker} FY{retrieved_chunk.fiscal_year} "
            f"{retrieved_chunk.section_id} [{retrieved_chunk.chunk_type}] "
            f"v={retrieved_chunk.vector_rank} k={retrieved_chunk.keyword_rank}  "
            f"{body_preview(retrieved_chunk.chunk_text)}"
        )


if __name__ == "__main__":
    main()
