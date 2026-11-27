# Task 3: Tools and Conversation Memory

## Setup and run

From the workspace root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r .\Task3\requirements.txt
Copy-Item .\Task3\.env.example .\Task3\.env
```

Set `OPENAI_API_KEY` in `Task3\.env`, then run:

```powershell
python .\Task3\app.py
```

The demo first sends two separate, one-message requests to demonstrate that
the SDK does not retain prior conversation context. It then runs a 15-turn
conversation whose early project code is recalled at turn 15. Actual output and
whether history compaction was needed depend on the selected model's response
length.

## Tools and tool loop

The strict JSON schemas describe `get_order_status`, `get_customer`, and
`calculate_discount`. The reusable async tool loop supports up to five rounds,
runs every call in a round concurrently, and appends each JSON result as a tool
message carrying the original `tool_call_id`. Unknown tools, invalid JSON or
arguments, and missing records are reported as `{"error":"..."}` tool results
instead of aborting the model's turn.

## Conversation memory

`Conversation` stores chat messages as role dictionaries and sends the
compacted full history on each request. It enforces a 500-token system prompt
budget, a 3000-token history budget, and a 1000-token output cap. When history
exceeds its budget, it summarizes older turns and keeps a sliding window of
recent turns. Counts use tiktoken's `o200k_base` encoding and include an
estimate for chat-message framing.

## Mock tests

Tests need no API key:

```powershell
Push-Location .\Task3
python -m unittest -v
Pop-Location
```
