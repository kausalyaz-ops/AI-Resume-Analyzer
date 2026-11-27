# Task 1: SDK Calls, Streaming and Cost

## Setup

From this directory, create and activate a virtual environment, then install
the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set the provider keys in `.env`. The pricing values in that file are examples;
verify and update them for the selected models and your account.

## SDK calls

`ask_openai(prompt)` and `ask_claude(prompt, system)` are asynchronous functions
using the official OpenAI and Anthropic SDKs. They print the answer, model, and
input/output token usage, return those values with the estimated cost, and log
each attempted API call to `usage.jsonl`. The log contains usage metadata but
does not store prompts or answers.

For example:

```python
import asyncio
from app import ask_claude, ask_openai

async def main():
    await ask_openai("Explain streaming in one sentence.")
    await ask_claude("Explain streaming in one sentence.", "Be concise.")

asyncio.run(main())
```

## Streaming endpoint

Start the API:

```powershell
python app.py
```

In another PowerShell window, stream an OpenAI response as Server-Sent Events:

```powershell
curl.exe -N -H "Content-Type: application/json" -d '{"prompt":"Explain streaming in one sentence."}' http://127.0.0.1:8000/chat/stream
```

Text chunks arrive as `data:` events; the final `done` event contains token
usage and cost. Inputs estimated above `MAX_INPUT_TOKENS` are rejected with
HTTP 413. Token counts are estimates using tiktoken's `o200k_base` encoding.

## Time-to-first-token comparison

Call the helper with a prompt to make one non-streaming and one streaming
request and print their timings:

```powershell
python -c "import asyncio; from app import benchmark_openai; asyncio.run(benchmark_openai('Explain streaming in one sentence.'))"
```

## Today's usage

`GET http://127.0.0.1:8000/usage` returns today's call count, input/output/total
tokens, and cost from the local JSON Lines log. Calls with provider errors are
also logged and count toward the call total; their token usage is zero or the
best estimate available.
