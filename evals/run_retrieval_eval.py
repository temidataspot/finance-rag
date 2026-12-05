"""Retrieval-only evaluation: evidence recall per configuration, with no LLM calls (free, fast).

Run from the project root:
    python -m evals.run_retrieval_eval
"""

import json
from collections import defaultdict
from datetime import datetime
from statistics import mean

from evals.golden_schema import load_golden_questions
from evals.run_eval import DEFAULT_GOLDEN_PATH, REPORTS_DIRECTORY
from evals.scoring import evidence_is_retrieved
from generation.answer_question import (
    DEFAULT_TOP_K,
    MAX_SOURCE_TOKENS,
    fit_chunks_to_token_budget,
)
from ingestion.chunkers import FIXED_V1, LAYOUT_V1, count_tokens
from retrieval.search import RetrievalFilters, search

RETRIEVAL_CONFIGURATIONS = [
    {"name": "fixed_v1 + hybrid", "chunker_version": FIXED_V1, "retrieval_mode": "hybrid"},
    {"name": "fixed_v1 + vector", "chunker_version": FIXED_V1, "retrieval_mode": "vector"},
    {"name": "layout_v1 + hybrid", "chunker_version": LAYOUT_V1, "retrieval_mode": "hybrid"},
    {"name": "layout_v1 + vector", "chunker_version": LAYOUT_V1, "retrieval_mode": "vector"},
]


def evaluate_configuration(
    golden_questions: list, chunker_version: str, retrieval_mode: str
) -> dict:
    question_recalls: dict[str, float] = {}
    recalls_by_type: dict[str, list[float]] = defaultdict(list)
    context_token_counts: list[int] = []

    for golden_question in golden_questions:
        if not golden_question.evidence:
            continue  # refusal questions have nothing to retrieve
        retrieved_chunks = search(
            golden_question.question,
            RetrievalFilters(
                company_tickers=tuple(golden_question.company_tickers),
                fiscal_years=tuple(golden_question.fiscal_years),
            ),
            retrieval_mode=retrieval_mode,
            chunker_version=chunker_version,
            top_k=DEFAULT_TOP_K,
        )
        # Same token budget as the real pipeline, so we measure what the model would see.
        given_chunks = fit_chunks_to_token_budget(retrieved_chunks, MAX_SOURCE_TOKENS)
        context_token_counts.append(
            sum(count_tokens(given_chunk.chunk_text) for given_chunk in given_chunks)
        )

        evidence_found_flags = [
            evidence_is_retrieved(evidence, given_chunks) for evidence in golden_question.evidence
        ]
        question_recall = sum(evidence_found_flags) / len(evidence_found_flags)
        question_recalls[golden_question.question_id] = question_recall
        recalls_by_type[golden_question.question_type].append(question_recall)

    return {
        "mean_evidence_recall": round(mean(question_recalls.values()), 3),
        "questions_with_all_evidence": sum(
            1 for question_recall in question_recalls.values() if question_recall == 1.0
        ),
        "questions_scored": len(question_recalls),
        "mean_context_tokens": round(mean(context_token_counts)),
        "recall_by_type": {
            question_type: round(mean(type_recalls), 2)
            for question_type, type_recalls in sorted(recalls_by_type.items())
        },
        "question_recalls": question_recalls,
    }


def main() -> None:
    golden_questions = load_golden_questions(DEFAULT_GOLDEN_PATH)
    configuration_results = {}

    for retrieval_configuration in RETRIEVAL_CONFIGURATIONS:
        print(f"Evaluating {retrieval_configuration['name']} ...")
        configuration_results[retrieval_configuration["name"]] = evaluate_configuration(
            golden_questions,
            retrieval_configuration["chunker_version"],
            retrieval_configuration["retrieval_mode"],
        )

    print(f"\n{'Configuration':<20} {'Mean recall':>12} {'All evidence':>13} {'Context tok':>12}")
    for configuration_name, configuration_result in configuration_results.items():
        all_evidence_text = (
            f"{configuration_result['questions_with_all_evidence']}"
            f"/{configuration_result['questions_scored']}"
        )
        print(
            f"{configuration_name:<20} {configuration_result['mean_evidence_recall']:>12} "
            f"{all_evidence_text:>13} {configuration_result['mean_context_tokens']:>12}"
        )

    question_types = sorted(
        {
            question_type
            for configuration_result in configuration_results.values()
            for question_type in configuration_result["recall_by_type"]
        }
    )
    print(f"\n{'Recall by type':<20} " + " ".join(f"{name:>20}" for name in configuration_results))
    for question_type in question_types:
        type_recalls = [
            configuration_result["recall_by_type"].get(question_type, "-")
            for configuration_result in configuration_results.values()
        ]
        print(f"{question_type:<20} " + " ".join(f"{str(recall):>20}" for recall in type_recalls))

    run_directory = REPORTS_DIRECTORY / f"{datetime.now():%Y%m%d_%H%M%S}_retrieval_only"
    run_directory.mkdir(parents=True, exist_ok=True)
    (run_directory / "summary.json").write_text(
        json.dumps(configuration_results, indent=2), encoding="utf-8"
    )
    print(f"\nSaved to {run_directory}")


if __name__ == "__main__":
    main()
