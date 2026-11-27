import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import tiktoken
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
USAGE_LOG = Path(os.getenv("USAGE_LOG_PATH", str(BASE_DIR / "usage.jsonl")))
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-3-5-haiku-latest")
MAX_INPUT_TOKENS = int(os.getenv("MAX_INPUT_TOKENS", "8000"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))
OPENAI_INPUT_COST_PER_1M = float(os.getenv("OPENAI_INPUT_COST_PER_1M", "0.15"))
OPENAI_OUTPUT_COST_PER_1M = float(os.getenv("OPENAI_OUTPUT_COST_PER_1M", "0.60"))
CLAUDE_INPUT_COST_PER_1M = float(os.getenv("CLAUDE_INPUT_COST_PER_1M", "0.80"))
CLAUDE_OUTPUT_COST_PER_1M = float(os.getenv("CLAUDE_OUTPUT_COST_PER_1M", "4.00"))

_LOG_LOCK = threading.Lock()
_ENCODING = tiktoken.get_encoding("o200k_base")

app = FastAPI(title="Task 1 - SDK Calls, Streaming and Cost")


class ChatRequest(BaseModel):
    prompt: str


def count_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate message tokens with tiktoken's o200k_base encoding."""
    return sum(len(_ENCODING.encode(message.get("content", ""))) for message in messages)


def _check_token_limit(messages: list[dict[str, str]]) -> int:
    token_count = count_tokens(messages)
    if token_count > MAX_INPUT_TOKENS:
        raise HTTPException(
            status_code=413,
            detail=f"Request has {token_count} estimated tokens; limit is {MAX_INPUT_TOKENS}.",
        )
    return token_count


def _calculate_cost(
    provider: str, input_tokens: int, output_tokens: int
) -> float:
    if provider == "openai":
        input_rate, output_rate = (
            OPENAI_INPUT_COST_PER_1M,
            OPENAI_OUTPUT_COST_PER_1M,
        )
    elif provider == "claude":
        input_rate, output_rate = (
            CLAUDE_INPUT_COST_PER_1M,
            CLAUDE_OUTPUT_COST_PER_1M,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def _write_call_log(record: dict[str, Any]) -> None:
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with USAGE_LOG.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record, separators=(",", ":")) + "\n")


def _usage_record(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    started_at: datetime,
    duration_seconds: float,
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    cost = _calculate_cost(provider, input_tokens, output_tokens)
    record: dict[str, Any] = {
        "timestamp": started_at.astimezone().isoformat(),
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost": cost,
        "duration_seconds": round(duration_seconds, 6),
        "status": status,
    }
    if error:
        record["error"] = error
    return record


def _print_result(
    answer: str, model: str, input_tokens: int, output_tokens: int
) -> None:
    print(f"Answer: {answer}")
    print(f"Model: {model}")
    print(
        f"Token usage: input={input_tokens}, output={output_tokens}, "
        f"total={input_tokens + output_tokens}"
    )


async def ask_openai(prompt: str) -> dict[str, Any]:
    messages = [{"role": "user", "content": prompt}]
    estimated_tokens = _check_token_limit(messages)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment or .env file.")

    started_at = datetime.now().astimezone()
    start_time = time.perf_counter()
    try:
        async with AsyncOpenAI(api_key=api_key) as client:
            response = await client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                max_tokens=MAX_OUTPUT_TOKENS,
            )
            answer = response.choices[0].message.content or ""
            input_tokens = (
                response.usage.prompt_tokens if response.usage else estimated_tokens
            )
            output_tokens = response.usage.completion_tokens if response.usage else 0
    except Exception as exc:
        _write_call_log(
            _usage_record(
                "openai",
                OPENAI_MODEL,
                0,
                0,
                started_at,
                time.perf_counter() - start_time,
                "error",
                str(exc),
            )
        )
        raise

    result = {
        "answer": answer,
        "model": response.model,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "cost": _calculate_cost("openai", input_tokens, output_tokens),
    }
    _write_call_log(
        _usage_record(
            "openai",
            response.model,
            input_tokens,
            output_tokens,
            started_at,
            time.perf_counter() - start_time,
            "success",
        )
    )
    _print_result(answer, response.model, input_tokens, output_tokens)
    return result


async def ask_claude(prompt: str, system: str) -> dict[str, Any]:
    messages = [{"role": "user", "content": prompt}]
    estimated_tokens = _check_token_limit(
        [{"role": "system", "content": system}, *messages]
    )
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set in the environment or .env file."
        )

    started_at = datetime.now().astimezone()
    start_time = time.perf_counter()
    try:
        async with AsyncAnthropic(api_key=api_key) as client:
            response = await client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=messages,
            )
            answer = "".join(
                block.text for block in response.content if block.type == "text"
            )
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
    except Exception as exc:
        _write_call_log(
            _usage_record(
                "claude",
                CLAUDE_MODEL,
                0,
                0,
                started_at,
                time.perf_counter() - start_time,
                "error",
                str(exc),
            )
        )
        raise

    result = {
        "answer": answer,
        "model": response.model,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "cost": _calculate_cost("claude", input_tokens, output_tokens),
    }
    _write_call_log(
        _usage_record(
            "claude",
            response.model,
            input_tokens,
            output_tokens,
            started_at,
            time.perf_counter() - start_time,
            "success",
        )
    )
    _print_result(answer, response.model, input_tokens, output_tokens)
    return result


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    messages = [{"role": "user", "content": request.prompt}]
    estimated_tokens = _check_token_limit(messages)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503, detail="OPENAI_API_KEY is not configured."
        )

    async def stream_events():
        started_at = datetime.now().astimezone()
        start_time = time.perf_counter()
        input_tokens = 0
        output_tokens = 0
        try:
            async with AsyncOpenAI(api_key=api_key) as client:
                stream = await client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=messages,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                async for chunk in stream:
                    if chunk.usage:
                        input_tokens = chunk.usage.prompt_tokens
                        output_tokens = chunk.usage.completion_tokens
                    for choice in chunk.choices:
                        text = choice.delta.content
                        if text:
                            yield f"data: {json.dumps({'text': text})}\n\n"

            if input_tokens == 0:
                input_tokens = estimated_tokens
            usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
            cost = _calculate_cost("openai", input_tokens, output_tokens)
            _write_call_log(
                _usage_record(
                    "openai",
                    OPENAI_MODEL,
                    input_tokens,
                    output_tokens,
                    started_at,
                    time.perf_counter() - start_time,
                    "success",
                )
            )
            yield f"event: done\ndata: {json.dumps({'usage': usage, 'cost': cost})}\n\n"
        except Exception as exc:
            _write_call_log(
                _usage_record(
                    "openai",
                    OPENAI_MODEL,
                    input_tokens,
                    output_tokens,
                    started_at,
                    time.perf_counter() - start_time,
                    "error",
                    str(exc),
                )
            )
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/usage")
async def usage_today() -> dict[str, Any]:
    today = datetime.now().astimezone().date()
    totals = {
        "date": today.isoformat(),
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost": 0.0,
    }
    if not USAGE_LOG.exists():
        return totals

    try:
        with USAGE_LOG.open("r", encoding="utf-8") as log_file:
            for line in log_file:
                record = json.loads(line)
                timestamp = datetime.fromisoformat(record["timestamp"])
                if timestamp.astimezone().date() != today:
                    continue
                totals["calls"] += 1
                for field in ("input_tokens", "output_tokens", "total_tokens"):
                    totals[field] += int(record.get(field, 0))
                totals["cost"] += float(record.get("cost", 0.0))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not read usage log: {exc}"
        ) from exc

    totals["cost"] = round(totals["cost"], 10)
    return totals


async def benchmark_openai(prompt: str) -> dict[str, float]:
    """Compare complete-response latency with streaming time to first token."""
    non_stream_start = time.perf_counter()
    await ask_openai(prompt)
    non_stream_seconds = time.perf_counter() - non_stream_start

    messages = [{"role": "user", "content": prompt}]
    estimated_tokens = _check_token_limit(messages)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment or .env file.")

    started_at = datetime.now().astimezone()
    stream_start = time.perf_counter()
    first_token_seconds: float | None = None
    input_tokens = 0
    output_tokens = 0
    try:
        async with AsyncOpenAI(api_key=api_key) as client:
            stream = await client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                max_tokens=MAX_OUTPUT_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
            )
            async for chunk in stream:
                if chunk.usage:
                    input_tokens = chunk.usage.prompt_tokens
                    output_tokens = chunk.usage.completion_tokens
                for choice in chunk.choices:
                    if choice.delta.content and first_token_seconds is None:
                        first_token_seconds = time.perf_counter() - stream_start
        if input_tokens == 0:
            input_tokens = estimated_tokens
        _write_call_log(
            _usage_record(
                "openai",
                OPENAI_MODEL,
                input_tokens,
                output_tokens,
                started_at,
                time.perf_counter() - stream_start,
                "success",
            )
        )
    except Exception as exc:
        _write_call_log(
            _usage_record(
                "openai",
                OPENAI_MODEL,
                input_tokens,
                output_tokens,
                started_at,
                time.perf_counter() - stream_start,
                "error",
                str(exc),
            )
        )
        raise

    if first_token_seconds is None:
        raise RuntimeError("The streaming response completed without a text token.")
    print(
        f"Non-streaming: first output after {non_stream_seconds:.2f} s | "
        f"Streaming: first token after {first_token_seconds:.2f} s"
    )
    return {
        "non_streaming_seconds": non_stream_seconds,
        "streaming_first_token_seconds": first_token_seconds,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
