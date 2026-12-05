"""Answer a question from the filings: hybrid retrieval -> grounded prompt -> LLM -> checks.

Try it from the project root:
    python -m generation.answer_question "What were Apple's net sales?" --company AAPL --year 2024
"""

import argparse
import re
import time
from dataclasses import dataclass

from core.settings import get_settings
from generation.llm_client import GroqChatClient, get_chat_client
from generation.prompts import (
    INSUFFICIENT_EVIDENCE_MARKER,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_message,
)
from ingestion.chunkers import FIXED_V1, LAYOUT_V1, count_tokens
from retrieval.search import (
    DEFAULT_RETRIEVAL_MODE,
    RETRIEVAL_MODES,
    RetrievalFilters,
    RetrievedChunk,
    search,
)

DEFAULT_TOP_K = 8
# Groq free tier: gpt-oss-120b allows 8,000 tokens/minute, and each request counts prompt
# + max_completion_tokens (2,048). ~400 go to instructions and question, so sources get ~4,800.
MAX_SOURCE_TOKENS = 4800
# Accept ASCII [S1] and the full-width 【S1】 that gpt-oss models often emit.
BRACKETED_TEXT_PATTERN = re.compile(r"[\[【]([^\]】]*)[\]】]")
SOURCE_NUMBER_PATTERN = re.compile(r"S(\d+)")


@dataclass(frozen=True)
class AnswerResult:
    question: str
    answer_text: str
    refused: bool
    cited_source_numbers: tuple[int, ...]
    cited_chunk_ids: tuple[int, ...]
    invalid_source_numbers: tuple[int, ...]  # cited but not among the provided sources
    retrieved_chunks: tuple[RetrievedChunk, ...]
    model: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    retrieval_seconds: float
    generation_seconds: float
    dropped_chunk_count: int


def extract_cited_source_numbers(answer_text: str) -> list[int]:
    """Find [S3], [S2, S5], [S1][S4] ... and return the numbers in first-seen order."""
    cited_source_numbers: list[int] = []
    for bracketed_text in BRACKETED_TEXT_PATTERN.findall(answer_text):
        for source_number_text in SOURCE_NUMBER_PATTERN.findall(bracketed_text):
            source_number = int(source_number_text)
            if source_number not in cited_source_numbers:
                cited_source_numbers.append(source_number)
    return cited_source_numbers


def fit_chunks_to_token_budget(
    retrieved_chunks: list[RetrievedChunk], max_source_tokens: int
) -> list[RetrievedChunk]:
    """Keep chunks in rank order while they fit; skip any that would exceed the budget."""
    kept_chunks: list[RetrievedChunk] = []
    used_token_count = 0
    for retrieved_chunk in retrieved_chunks:
        chunk_token_count = count_tokens(retrieved_chunk.chunk_text)
        if used_token_count + chunk_token_count > max_source_tokens:
            continue
        kept_chunks.append(retrieved_chunk)
        used_token_count += chunk_token_count
    return kept_chunks


def is_refusal(answer_text: str) -> bool:
    return answer_text.lstrip(" *_`#").upper().startswith(INSUFFICIENT_EVIDENCE_MARKER)


def answer_question(
    question: str,
    filters: RetrievalFilters | None = None,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    chunker_version: str = LAYOUT_V1,
    top_k: int = DEFAULT_TOP_K,
    chat_client: GroqChatClient | None = None,
    model: str | None = None,
    max_source_tokens: int = MAX_SOURCE_TOKENS,
) -> AnswerResult:
    if filters is None:
        filters = RetrievalFilters()
    generation_model = model or get_settings().generation_model

    retrieval_start_time = time.monotonic()
    retrieved_chunks = search(
        question,
        filters,
        retrieval_mode=retrieval_mode,
        chunker_version=chunker_version,
        top_k=top_k,
    )
    retrieval_seconds = time.monotonic() - retrieval_start_time
    budgeted_chunks = fit_chunks_to_token_budget(retrieved_chunks, max_source_tokens)
    dropped_chunk_count = len(retrieved_chunks) - len(budgeted_chunks)
    retrieved_chunks = budgeted_chunks

    chat_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, retrieved_chunks)},
    ]
    if chat_client is None:
        with get_chat_client() as owned_chat_client:
            chat_response = owned_chat_client.complete(
                model=generation_model, messages=chat_messages
            )
    else:
        chat_response = chat_client.complete(model=generation_model, messages=chat_messages)

    cited_source_numbers = extract_cited_source_numbers(chat_response.text)
    valid_source_numbers = [
        source_number
        for source_number in cited_source_numbers
        if 1 <= source_number <= len(retrieved_chunks)
    ]
    return AnswerResult(
        question=question,
        answer_text=chat_response.text,
        refused=is_refusal(chat_response.text),
        cited_source_numbers=tuple(cited_source_numbers),
        cited_chunk_ids=tuple(
            retrieved_chunks[source_number - 1].chunk_id for source_number in valid_source_numbers
        ),
        invalid_source_numbers=tuple(
            source_number
            for source_number in cited_source_numbers
            if source_number not in valid_source_numbers
        ),
        retrieved_chunks=tuple(retrieved_chunks),
        model=chat_response.model,
        prompt_version=PROMPT_VERSION,
        prompt_tokens=chat_response.prompt_tokens,
        completion_tokens=chat_response.completion_tokens,
        retrieval_seconds=retrieval_seconds,
        generation_seconds=chat_response.latency_seconds,
        dropped_chunk_count=dropped_chunk_count,
    )


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("question")
    argument_parser.add_argument("--company", action="append", default=[])
    argument_parser.add_argument("--year", action="append", type=int, default=[])
    argument_parser.add_argument("--mode", choices=RETRIEVAL_MODES, default="hybrid")
    argument_parser.add_argument(
        "--chunker-version", choices=[FIXED_V1, LAYOUT_V1], default=LAYOUT_V1
    )
    arguments = argument_parser.parse_args()

    answer_result = answer_question(
        arguments.question,
        RetrievalFilters(
            company_tickers=tuple(arguments.company), fiscal_years=tuple(arguments.year)
        ),
        retrieval_mode=arguments.mode,
        chunker_version=arguments.chunker_version,
    )

    print(f"\nANSWER ({answer_result.model}, prompt {answer_result.prompt_version}):")
    print(answer_result.answer_text)
    print(f"\nrefused: {answer_result.refused}")
    print("cited sources:")
    for source_number in answer_result.cited_source_numbers:
        if source_number in answer_result.invalid_source_numbers:
            print(f"  [S{source_number}] INVALID: no such source")
            continue
        cited_chunk = answer_result.retrieved_chunks[source_number - 1]
        print(
            f"  [S{source_number}] chunk {cited_chunk.chunk_id}: {cited_chunk.company_ticker} "
            f"FY{cited_chunk.fiscal_year} · {cited_chunk.section_id} · {cited_chunk.chunk_type}"
        )
    print(
        f"\nretrieval {answer_result.retrieval_seconds:.2f}s · "
        f"generation {answer_result.generation_seconds:.2f}s · "
        f"tokens {answer_result.prompt_tokens} in / {answer_result.completion_tokens} out"
    )


if __name__ == "__main__":
    main()
