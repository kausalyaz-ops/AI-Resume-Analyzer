# Task 2: Reliability, Retries and Async

## Setup and run

From this directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `Task2\.env`, then run from the Task2 directory:

```powershell
python .\app.py
```

You can also run `python .\Task2\app.py` from the workspace root; the script
loads `.env` from the `Task2` directory either way. If the key is missing, it
prints the expected `.env` path and exits before creating the SDK client.

The program sends ten questions sequentially, then sends them concurrently
using `asyncio.gather` with a semaphore limit of three. It prints each batch's
elapsed time and preserves an individual error result if one question fails.

## Retry policy

`call_with_retries` uses Tenacity with `wait_exponential` and at most five
attempts. It retries only HTTP 429 and 5xx errors; a 401 and other errors are
returned immediately. Each scheduled retry logs the failed attempt number,
HTTP status, and delay. For example, two 429s followed by success log waits
of 1 and 2 seconds.

- Exponential backoff increases the delay after each failed attempt.
- This implementation's `wait_exponential` waits 1, 2, 4, then 8 seconds.
- Jitter adds randomness to delays so clients do not retry in sync.
- Jitter is not enabled here, keeping the example delays deterministic.

## Mock verification

No API key is needed to run the retry and concurrency tests:

```powershell
python -m unittest -v
```
