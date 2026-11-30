"""Check the Groq connection and show what each configured model returns.

Run from the project root:
    python -m generation.llm_smoke_test
"""

from core.settings import get_settings
from generation.llm_client import get_chat_client


def main() -> None:
    settings = get_settings()
    with get_chat_client() as chat_client:
        for model in (settings.generation_model, settings.judge_model):
            chat_response = chat_client.complete(
                model=model,
                messages=[{"role": "user", "content": "In one sentence: what is a 10-K filing?"}],
                max_completion_tokens=512,
            )
            print(
                f"\n=== {chat_response.model}  ({chat_response.latency_seconds:.1f}s, "
                f"{chat_response.prompt_tokens} tokens in / "
                f"{chat_response.completion_tokens} tokens out)"
            )
            print("message fields:", sorted(chat_response.raw_message))
            print("answer:", chat_response.text)


if __name__ == "__main__":
    main()
