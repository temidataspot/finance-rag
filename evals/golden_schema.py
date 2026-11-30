"""Schema for golden evaluation questions (evals/golden/*.jsonl), one JSON object per line."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

QuestionType = Literal[
    "lookup",
    "table",
    "multi_year",
    "calculation",
    "cross_company",
    "unanswerable",
    "false_premise",
]
ExpectedBehaviour = Literal["answer", "refuse", "correct_premise"]
ValueUnit = Literal["usd_millions", "usd", "percent", "count", "ratio"]


class ExpectedValue(BaseModel):
    value: float
    unit: ValueUnit
    absolute_tolerance: float = 0.0
    description: str


class Evidence(BaseModel):
    company_ticker: str
    fiscal_year: int  # the filing (document) that contains the evidence
    evidence_text: str = Field(min_length=3)  # short exact snippet of the filing text
    section_id: str | None = None


class GoldenQuestion(BaseModel):
    question_id: str = Field(pattern=r"^q\d{4}$")
    question: str
    question_type: QuestionType
    expected_behaviour: ExpectedBehaviour
    expected_answer: str
    expected_values: list[ExpectedValue] = []
    evidence: list[Evidence] = []
    company_tickers: list[str] = []  # ideal retrieval filters
    fiscal_years: list[int] = []
    author: Literal["human", "llm_drafted_human_verified"] = "human"
    notes: str = ""

    @model_validator(mode="after")
    def check_consistency(self) -> "GoldenQuestion":
        if self.expected_behaviour in ("answer", "correct_premise") and not self.evidence:
            raise ValueError(f"{self.question_id}: needs evidence for its expected answer")
        if self.expected_behaviour == "refuse" and self.evidence:
            raise ValueError(f"{self.question_id}: a refusal question should have no evidence")
        if (self.question_type == "unanswerable") != (self.expected_behaviour == "refuse"):
            raise ValueError(f"{self.question_id}: unanswerable <-> refuse must go together")
        if (self.question_type == "false_premise") != (
            self.expected_behaviour == "correct_premise"
        ):
            raise ValueError(f"{self.question_id}: false_premise <-> correct_premise go together")
        return self


def load_golden_questions(golden_path: Path) -> list[GoldenQuestion]:
    golden_questions: list[GoldenQuestion] = []
    for line_number, line in enumerate(golden_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            golden_questions.append(GoldenQuestion.model_validate_json(line))
        except ValidationError as validation_error:
            raise ValueError(
                f"{golden_path}:{line_number}: {validation_error}"
            ) from validation_error
    return golden_questions
