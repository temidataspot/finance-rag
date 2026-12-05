"""Export eval results and source text to docs/site-data.json for the GitHub Pages explorer.

Run from the project root (Docker running):
    python -m evals.export_site_data
"""

import json
from datetime import date
from pathlib import Path

from core.database import get_db_connection
from evals.golden_schema import load_golden_questions
from evals.run_eval import DEFAULT_GOLDEN_PATH, REPORTS_DIRECTORY

SITE_DATA_PATH = Path("docs/site-data.json")
FINAL_RUN_NAME = "layout_vector_ideal_percompany"
COMPARISON_RUNS = [
    ("layout_hybrid_ideal", "Hybrid, top 8"),
    ("layout_vector_ideal", "Vector, top 8"),
    ("layout_hybrid_ideal_k16", "Hybrid, top 16 (token-budgeted)"),
    ("layout_vector_ideal_percompany", "Vector, top 8, per-company search"),
]
CITED_TEXT_LIMIT = 3000
PREVIEW_TEXT_LIMIT = 280

CHUNK_TEXT_SQL = "SELECT chunk_id, chunk_text FROM chunks WHERE chunk_id = ANY(%s)"
CORPUS_SQL = """
    SELECT count(*), count(DISTINCT company_ticker), min(fiscal_year), max(fiscal_year)
    FROM documents
"""
CHUNK_COUNTS_SQL = "SELECT chunker_version, count(*) FROM chunks GROUP BY chunker_version"


def latest_complete_run(run_name: str) -> Path | None:
    """Newest report folder for this run name that finished (has a summary.json)."""
    summary_paths = sorted(REPORTS_DIRECTORY.glob(f"*_{run_name}/summary.json"))
    return summary_paths[-1].parent if summary_paths else None


def load_run(run_directory: Path) -> tuple[dict, list[dict]]:
    run_report = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    results_text = (run_directory / "results.jsonl").read_text(encoding="utf-8")
    question_results = [json.loads(line) for line in results_text.splitlines() if line.strip()]
    return run_report, question_results


def body_without_context_line(chunk_text: str) -> str:
    return chunk_text.split("\n\n", 1)[-1]


def main() -> None:
    golden_questions_by_id = {
        golden_question.question_id: golden_question
        for golden_question in load_golden_questions(DEFAULT_GOLDEN_PATH)
    }

    comparison_runs: list[dict] = []
    status_by_run: dict[str, dict[str, bool]] = {}
    for run_name, run_label in COMPARISON_RUNS:
        run_directory = latest_complete_run(run_name)
        if run_directory is None:
            print(f"Skipping {run_name}: no completed run found")
            continue
        run_report, question_results = load_run(run_directory)
        run_summary = run_report["summary"]
        comparison_runs.append(
            {
                "run_name": run_name,
                "label": run_label,
                "code_correct": run_summary["code_correct"],
                "mean_evidence_recall": run_summary["mean_evidence_recall"],
                "prompt_tokens": run_summary["tokens"]["prompt_total"],
                "code_correct_by_type": run_summary["code_correct_by_type"],
            }
        )
        status_by_run[run_name] = {
            question_result["question_id"]: question_result["scores"]["code_correct"]
            for question_result in question_results
        }

    final_run_directory = latest_complete_run(FINAL_RUN_NAME)
    if final_run_directory is None:
        raise SystemExit(f"No completed run named {FINAL_RUN_NAME}; run the eval first.")
    final_report, final_results = load_run(final_run_directory)

    needed_chunk_ids = sorted(
        {
            retrieved_chunk["chunk_id"]
            for question_result in final_results
            for retrieved_chunk in question_result.get("retrieved_chunks", [])
        }
    )
    with get_db_connection() as db_connection:
        chunk_text_by_id = {
            chunk_id: chunk_text
            for chunk_id, chunk_text in db_connection.execute(
                CHUNK_TEXT_SQL, (needed_chunk_ids,)
            ).fetchall()
        }
        corpus_row = db_connection.execute(CORPUS_SQL).fetchone()
        chunk_count_rows = db_connection.execute(CHUNK_COUNTS_SQL).fetchall()

    exported_questions: list[dict] = []
    for question_result in final_results:
        golden_question = golden_questions_by_id[question_result["question_id"]]
        cited_chunk_ids = set(question_result.get("cited_chunk_ids", []))

        exported_sources: list[dict] = []
        for source_number, retrieved_chunk in enumerate(
            question_result.get("retrieved_chunks", []), start=1
        ):
            chunk_body = body_without_context_line(
                chunk_text_by_id.get(retrieved_chunk["chunk_id"], "")
            )
            is_cited = retrieved_chunk["chunk_id"] in cited_chunk_ids
            text_limit = CITED_TEXT_LIMIT if is_cited else PREVIEW_TEXT_LIMIT
            exported_sources.append(
                {
                    "source_number": source_number,
                    "chunk_id": retrieved_chunk["chunk_id"],
                    "company_ticker": retrieved_chunk["company_ticker"],
                    "fiscal_year": retrieved_chunk["fiscal_year"],
                    "section_id": retrieved_chunk["section_id"],
                    "chunk_type": retrieved_chunk["chunk_type"],
                    "vector_rank": retrieved_chunk.get("vector_rank"),
                    "cited": is_cited,
                    "text": chunk_body[:text_limit],
                    "truncated": len(chunk_body) > text_limit,
                }
            )

        exported_questions.append(
            {
                "question_id": golden_question.question_id,
                "question_type": golden_question.question_type,
                "question": golden_question.question,
                "expected_behaviour": golden_question.expected_behaviour,
                "expected_answer": golden_question.expected_answer,
                "evidence": [
                    {
                        "company_ticker": evidence.company_ticker,
                        "fiscal_year": evidence.fiscal_year,
                        "evidence_text": evidence.evidence_text,
                    }
                    for evidence in golden_question.evidence
                ],
                "notes": golden_question.notes,
                "answer_text": question_result.get("answer_text", ""),
                "error": question_result.get("error"),
                "refused": question_result.get("refused", False),
                "scores": question_result["scores"],
                "status_by_run": {
                    run_name: run_statuses.get(golden_question.question_id)
                    for run_name, run_statuses in status_by_run.items()
                },
                "sources": exported_sources,
            }
        )

    retrieval_only_paths = sorted(REPORTS_DIRECTORY.glob("*_retrieval_only/summary.json"))
    retrieval_only_results = (
        json.loads(retrieval_only_paths[-1].read_text(encoding="utf-8"))
        if retrieval_only_paths
        else {}
    )

    filing_count, company_count, first_year, last_year = corpus_row or (0, 0, None, None)
    site_data = {
        "generated_on": date.today().isoformat(),
        "corpus": {
            "filings": filing_count,
            "companies": company_count,
            "fiscal_years": f"{first_year}–{last_year}",
            "chunks_by_version": {version: count for version, count in chunk_count_rows},
        },
        "final_run": {
            "run_name": FINAL_RUN_NAME,
            "config": final_report["config"],
            "summary": final_report["summary"],
        },
        "comparison_runs": comparison_runs,
        "retrieval_only": retrieval_only_results,
        "questions": exported_questions,
    }

    SITE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    SITE_DATA_PATH.write_text(json.dumps(site_data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"Wrote {SITE_DATA_PATH} ({SITE_DATA_PATH.stat().st_size / 1024:.0f} KB): "
        f"{len(exported_questions)} questions, {len(comparison_runs)} comparison runs, "
        f"{len(retrieval_only_results)} retrieval-only configurations"
    )


if __name__ == "__main__":
    main()
