"""Run the golden set through the full pipeline and score it with code (no LLM judge yet).

Run from the project root:
    python -m evals.run_eval --run-name baseline_layout
    python -m evals.run_eval --run-name fixed_chunks --chunker-version fixed_v1
"""

import argparse
import json
import math
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from core.settings import get_settings
from evals.golden_schema import GoldenQuestion, load_golden_questions
from evals.scoring import evidence_is_retrieved, expected_value_is_present
from generation.answer_question import AnswerResult, answer_question
from generation.llm_client import RateLimitWaitTooLongError, get_chat_client
from generation.prompts import PROMPT_VERSION
from ingestion.chunkers import FIXED_V1, LAYOUT_V1
from retrieval.search import DEFAULT_RETRIEVAL_MODE, RETRIEVAL_MODES, RetrievalFilters

DEFAULT_GOLDEN_PATH = Path("evals/golden/v1.jsonl")
REPORTS_DIRECTORY = Path("evals/reports")


def current_git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    rank_index = max(0, math.ceil(percentile / 100 * len(sorted_values)) - 1)
    return sorted_values[rank_index]


def score_question(golden_question: GoldenQuestion, answer_result: AnswerResult) -> dict:
    retrieved_chunks = list(answer_result.retrieved_chunks)
    cited_chunks = [
        retrieved_chunk
        for retrieved_chunk in retrieved_chunks
        if retrieved_chunk.chunk_id in answer_result.cited_chunk_ids
    ]

    evidence_found_flags = [
        evidence_is_retrieved(evidence, retrieved_chunks) for evidence in golden_question.evidence
    ]
    value_found_flags = [
        expected_value_is_present(expected_value, answer_result.answer_text)
        for expected_value in golden_question.expected_values
    ]

    if golden_question.expected_behaviour == "refuse":
        behaviour_correct = answer_result.refused
    else:
        behaviour_correct = not answer_result.refused

    numbers_correct = all(value_found_flags) if value_found_flags else None
    return {
        "evidence_recall": (
            sum(evidence_found_flags) / len(evidence_found_flags) if evidence_found_flags else None
        ),
        "numbers_matched": sum(value_found_flags),
        "numbers_expected": len(value_found_flags),
        "numbers_correct": numbers_correct,
        "behaviour_correct": behaviour_correct,
        "citation_supported": (
            any(
                evidence_is_retrieved(evidence, cited_chunks)
                for evidence in golden_question.evidence
            )
            if golden_question.evidence
            else None
        ),
        "invalid_citations": len(answer_result.invalid_source_numbers),
        "code_correct": behaviour_correct and numbers_correct is not False,
    }


def build_error_result(golden_question: GoldenQuestion, error_message: str) -> dict:
    """A question that crashed counts as a failure on every score that applies to it."""
    return {
        "question_id": golden_question.question_id,
        "question_type": golden_question.question_type,
        "question": golden_question.question,
        "error": error_message,
        "scores": {
            "evidence_recall": 0.0 if golden_question.evidence else None,
            "numbers_matched": 0,
            "numbers_expected": len(golden_question.expected_values),
            "numbers_correct": False if golden_question.expected_values else None,
            "behaviour_correct": False,
            "citation_supported": False if golden_question.evidence else None,
            "invalid_citations": 0,
            "code_correct": False,
        },
        "retrieval_seconds": 0.0,
        "generation_seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }


def summarise(question_results: list[dict]) -> dict:
    def pass_rate(results: list[dict], score_name: str) -> dict:
        applicable_scores = [
            result["scores"][score_name]
            for result in results
            if result["scores"][score_name] is not None
        ]
        return {
            "passed": sum(1 for score in applicable_scores if score),
            "total": len(applicable_scores),
        }

    results_by_type: dict[str, list[dict]] = defaultdict(list)
    for question_result in question_results:
        results_by_type[question_result["question_type"]].append(question_result)

    evidence_recalls = [
        result["scores"]["evidence_recall"]
        for result in question_results
        if result["scores"]["evidence_recall"] is not None
    ]
    retrieval_latencies = [result["retrieval_seconds"] for result in question_results]
    generation_latencies = [result["generation_seconds"] for result in question_results]
    total_latencies = [
        retrieval_seconds + generation_seconds
        for retrieval_seconds, generation_seconds in zip(
            retrieval_latencies, generation_latencies, strict=True
        )
    ]
    return {
        "code_correct": pass_rate(question_results, "code_correct"),
        "behaviour_correct": pass_rate(question_results, "behaviour_correct"),
        "numbers_correct": pass_rate(question_results, "numbers_correct"),
        "citation_supported": pass_rate(question_results, "citation_supported"),
        "mean_evidence_recall": round(mean(evidence_recalls), 3) if evidence_recalls else None,
        "invalid_citations": sum(
            result["scores"]["invalid_citations"] for result in question_results
        ),
        "errors": sum(1 for question_result in question_results if "error" in question_result),
        "code_correct_by_type": {
            question_type: pass_rate(type_results, "code_correct")
            for question_type, type_results in sorted(results_by_type.items())
        },
        "latency_seconds": {
            "retrieval_p50": round(nearest_rank_percentile(retrieval_latencies, 50), 2),
            "retrieval_p95": round(nearest_rank_percentile(retrieval_latencies, 95), 2),
            "generation_p50": round(nearest_rank_percentile(generation_latencies, 50), 2),
            "generation_p95": round(nearest_rank_percentile(generation_latencies, 95), 2),
            "total_p95": round(nearest_rank_percentile(total_latencies, 95), 2),
        },
        "tokens": {
            "prompt_total": sum(result["prompt_tokens"] for result in question_results),
            "completion_total": sum(result["completion_tokens"] for result in question_results),
        },
    }


def print_summary(run_summary: dict) -> None:
    def as_fraction(pass_counts: dict) -> str:
        return f"{pass_counts['passed']}/{pass_counts['total']}"

    print("\n=== SUMMARY ===")
    print(f"code_correct         {as_fraction(run_summary['code_correct'])}")
    print(f"behaviour_correct    {as_fraction(run_summary['behaviour_correct'])}")
    print(f"numbers_correct      {as_fraction(run_summary['numbers_correct'])}")
    print(f"citation_supported   {as_fraction(run_summary['citation_supported'])}")
    print(f"mean_evidence_recall {run_summary['mean_evidence_recall']}")
    print(f"invalid_citations    {run_summary['invalid_citations']}")
    print(f"errors               {run_summary['errors']}")
    print("by type:")
    for question_type, pass_counts in run_summary["code_correct_by_type"].items():
        print(f"  {question_type:<15} {as_fraction(pass_counts)}")
    print(f"latency (s): {run_summary['latency_seconds']}")
    print(f"tokens: {run_summary['tokens']}")


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--run-name", required=True)
    argument_parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    argument_parser.add_argument(
        "--chunker-version", choices=[FIXED_V1, LAYOUT_V1], default=LAYOUT_V1
    )
    argument_parser.add_argument("--mode", choices=RETRIEVAL_MODES, default=DEFAULT_RETRIEVAL_MODE)
    argument_parser.add_argument("--filters", choices=["ideal", "none"], default="ideal")
    argument_parser.add_argument("--top-k", type=int, default=8)
    arguments = argument_parser.parse_args()

    settings = get_settings()
    golden_questions = load_golden_questions(arguments.golden)
    run_directory = REPORTS_DIRECTORY / f"{datetime.now():%Y%m%d_%H%M%S}_{arguments.run_name}"
    run_directory.mkdir(parents=True, exist_ok=True)

    run_config = {
        "run_name": arguments.run_name,
        "golden_file": str(arguments.golden),
        "question_count": len(golden_questions),
        "chunker_version": arguments.chunker_version,
        "retrieval_mode": arguments.mode,
        "filters": arguments.filters,
        "top_k": arguments.top_k,
        "generation_model": settings.generation_model,
        "prompt_version": PROMPT_VERSION,
        "git_commit": current_git_commit(),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }

    question_results: list[dict] = []
    with get_chat_client() as chat_client:
        for question_number, golden_question in enumerate(golden_questions, start=1):
            retrieval_filters = (
                RetrievalFilters(
                    company_tickers=tuple(golden_question.company_tickers),
                    fiscal_years=tuple(golden_question.fiscal_years),
                )
                if arguments.filters == "ideal"
                else RetrievalFilters()
            )
            try:
                answer_result = answer_question(
                    golden_question.question,
                    retrieval_filters,
                    retrieval_mode=arguments.mode,
                    chunker_version=arguments.chunker_version,
                    top_k=arguments.top_k,
                    chat_client=chat_client,
                )
            except RateLimitWaitTooLongError:
                raise  # provider quota exhausted: stop now rather than fail every question
            except Exception as question_error:  # one failing question must not lose the run
                print(
                    f"[{question_number:>2}/{len(golden_questions)}] ! "
                    f"{golden_question.question_id} ERROR: {question_error}"
                )
                question_results.append(build_error_result(golden_question, str(question_error)))
                continue

            question_scores = score_question(golden_question, answer_result)
            question_results.append(
                {
                    "question_id": golden_question.question_id,
                    "question_type": golden_question.question_type,
                    "question": golden_question.question,
                    "expected_answer": golden_question.expected_answer,
                    "answer_text": answer_result.answer_text,
                    "refused": answer_result.refused,
                    "dropped_chunks": answer_result.dropped_chunk_count,
                    "cited_chunk_ids": list(answer_result.cited_chunk_ids),
                    "retrieved_chunks": [
                        {
                            key: value
                            for key, value in asdict(retrieved_chunk).items()
                            if key != "chunk_text"
                        }
                        for retrieved_chunk in answer_result.retrieved_chunks
                    ],
                    "scores": question_scores,
                    "retrieval_seconds": round(answer_result.retrieval_seconds, 3),
                    "generation_seconds": round(answer_result.generation_seconds, 3),
                    "prompt_tokens": answer_result.prompt_tokens,
                    "completion_tokens": answer_result.completion_tokens,
                }
            )
            status_mark = "✓" if question_scores["code_correct"] else "✗"
            print(
                f"[{question_number:>2}/{len(golden_questions)}] {status_mark} "
                f"{golden_question.question_id} {golden_question.question_type:<14} "
                f"recall={question_scores['evidence_recall']} "
                f"numbers={question_scores['numbers_matched']}/"
                f"{question_scores['numbers_expected']} "
                f"behaviour={'ok' if question_scores['behaviour_correct'] else 'WRONG'} "
                f"dropped={answer_result.dropped_chunk_count}"
            )

    run_summary = summarise(question_results)
    (run_directory / "results.jsonl").write_text(
        "\n".join(json.dumps(result, ensure_ascii=False) for result in question_results) + "\n",
        encoding="utf-8",
    )
    (run_directory / "summary.json").write_text(
        json.dumps({"config": run_config, "summary": run_summary}, indent=2), encoding="utf-8"
    )
    print_summary(run_summary)
    print(f"\nSaved to {run_directory}")


if __name__ == "__main__":
    main()
