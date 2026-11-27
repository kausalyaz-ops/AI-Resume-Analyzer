import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

ENV_FILE = Path(__file__).resolve().with_name(".env")
load_dotenv(dotenv_path=ENV_FILE)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("task2.retries")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "256"))
CONCURRENCY_LIMIT = 3
QUESTIONS = [
    "What is an API?",
    "What is asynchronous programming?",
    "Explain an HTTP 429 response.",
    "What is exponential backoff?",
    "What is a Python coroutine?",
    "What does asyncio.gather do?",
    "Why limit concurrent requests?",
    "What is a server error?",
    "What is a retry?",
    "How does an API key authenticate a request?",
]

T = TypeVar("T")
Operation = Callable[[], Awaitable[T]]


def _is_retryable(exception: BaseException) -> bool:
    status_code = getattr(exception, "status_code", None)
    return isinstance(status_code, int) and (
        status_code == 429 or 500 <= status_code <= 599
    )


def _log_retry(retry_state) -> None:
    exception = retry_state.outcome.exception()
    status_code = getattr(exception, "status_code", "unknown")
    wait_seconds = retry_state.next_action.sleep
    logger.warning(
        "Attempt %d failed (%s) -> wait %g s",
        retry_state.attempt_number,
        status_code,
        wait_seconds,
    )


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(5),
    before_sleep=_log_retry,
    reraise=True,
)
async def call_with_retries(operation: Operation[T]) -> T:
    """Run an async operation, retrying only rate limits and server errors."""
    return await operation()


async def ask_openai(prompt: str, client: AsyncOpenAI) -> str:
    response = await call_with_retries(
        lambda: client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_OUTPUT_TOKENS,
        )
    )
    return response.choices[0].message.content or ""


async def run_questions(
    questions: Sequence[str],
    client: AsyncOpenAI,
    concurrency: int,
) -> list[dict[str, str | None]]:
    """Run every question and return individual errors without cancelling peers."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(index: int, prompt: str) -> dict[str, str | None]:
        try:
            async with semaphore:
                answer = await ask_openai(prompt, client)
            return {"question": prompt, "answer": answer, "error": None}
        except Exception as exc:
            logger.error("Question %d failed: %s", index + 1, exc)
            return {"question": prompt, "answer": None, "error": str(exc)}

    if concurrency == 1:
        results = []
        for index, question in enumerate(questions):
            results.append(await run_one(index, question))
        return results

    return await asyncio.gather(
        *(run_one(index, question) for index, question in enumerate(questions))
    )


async def run_benchmark(
    client: AsyncOpenAI, questions: Sequence[str] = QUESTIONS
) -> dict[str, object]:
    sequential_start = time.perf_counter()
    sequential_results = await run_questions(questions, client, concurrency=1)
    sequential_seconds = time.perf_counter() - sequential_start

    parallel_start = time.perf_counter()
    parallel_results = await run_questions(
        questions, client, concurrency=CONCURRENCY_LIMIT
    )
    parallel_seconds = time.perf_counter() - parallel_start

    print(
        f"Sequential {sequential_seconds:.2f} s | "
        f"Parallel (limit {CONCURRENCY_LIMIT}) {parallel_seconds:.2f} s"
    )
    return {
        "sequential_seconds": sequential_seconds,
        "parallel_seconds": parallel_seconds,
        "sequential_results": sequential_results,
        "parallel_results": parallel_results,
    }


async def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            f"OPENAI_API_KEY is missing. Set it in {ENV_FILE} or the environment."
        )
    async with AsyncOpenAI() as client:
        await run_benchmark(client)


if __name__ == "__main__":
    asyncio.run(main())
