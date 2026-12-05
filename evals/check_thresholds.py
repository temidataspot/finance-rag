"""Exit 1 if an eval run falls below the thresholds in evals/thresholds.json.

Run from the project root, after an eval:
    python -m evals.check_thresholds                                     # latest run
    python -m evals.check_thresholds evals/reports/<run folder>/summary.json
"""

import json
import sys
from pathlib import Path

from evals.run_eval import REPORTS_DIRECTORY

THRESHOLDS_PATH = Path("evals/thresholds.json")


def find_summary_path() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    summary_paths = sorted(REPORTS_DIRECTORY.glob("*/summary.json"))
    if not summary_paths:
        print("No eval runs found. Run: python -m evals.run_eval --run-name <name>")
        raise SystemExit(2)
    return summary_paths[-1]


def main() -> None:
    summary_path = find_summary_path()
    run_report = json.loads(summary_path.read_text(encoding="utf-8"))
    run_summary = run_report["summary"]
    thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))

    unanswerable_counts = run_summary["code_correct_by_type"].get("unanswerable", {"passed": 0})
    threshold_checks = [
        (
            "code_correct",
            run_summary["code_correct"]["passed"],
            ">=",
            thresholds["min_code_correct"],
        ),
        (
            "mean_evidence_recall",
            run_summary["mean_evidence_recall"] or 0.0,
            ">=",
            thresholds["min_mean_evidence_recall"],
        ),
        (
            "unanswerable_correct",
            unanswerable_counts["passed"],
            ">=",
            thresholds["min_unanswerable_correct"],
        ),
        (
            "invalid_citations",
            run_summary["invalid_citations"],
            "<=",
            thresholds["max_invalid_citations"],
        ),
        ("errors", run_summary.get("errors", 0), "<=", thresholds["max_errors"]),
    ]

    print(f"Eval gate: {summary_path.parent.name}")
    any_check_failed = False
    for check_name, actual_value, comparison, limit_value in threshold_checks:
        check_passed = (
            actual_value >= limit_value if comparison == ">=" else actual_value <= limit_value
        )
        any_check_failed = any_check_failed or not check_passed
        print(
            f"  {'PASS' if check_passed else 'FAIL'}  {check_name}: {actual_value} "
            f"(required {comparison} {limit_value})"
        )

    if any_check_failed:
        raise SystemExit(1)
    print("Gate passed.")


if __name__ == "__main__":
    main()
