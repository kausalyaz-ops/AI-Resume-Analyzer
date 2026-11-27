# Task 4: Secured FastAPI Backend with Tests

## Setup

From the workspace root:

```powershell
pip install -r .\Task4\requirements.txt
Copy-Item .\Task4\.env.example .\Task4\.env
```

Set `TASK4_API_KEY` to a private random secret and set `OPENAI_API_KEY` before
running with a real provider. Start the server from the workspace root:

```powershell
python .\Task4\app.py
```

The API key is sent in the `x-api-key` header. `/health` is public. All session
routes require authentication:

```powershell
$headers = @{ "x-api-key" = "your-task4-api-key" }
$session = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/sessions -Headers $headers -ContentType "application/json" -Body '{"title":"Support"}'
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/sessions/$($session.id)/chat" -Headers $headers -ContentType "application/json" -Body '{"message":"Hello"}'
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/sessions/$($session.id)/messages" -Headers $headers
```

The in-memory store is intended for this exercise; sessions are lost when the
process restarts. Configure CORS for the two local development origins in
`ALLOWED_ORIGINS` before deploying to a different frontend.

## Error behavior

Errors use a consistent JSON shape: `{"error":{"code":"...","message":"..."}}`.
Missing keys return 401, invalid keys return 403, missing sessions return 404,
messages longer than 2000 characters return 413, and provider failures return
502. Empty messages return 422.

## Tests and coverage

```powershell
Push-Location .\Task4
python -m pytest -q --cov=app --cov-report=term-missing --cov-fail-under=80
Pop-Location
```

The tests override settings, the in-memory store, and the LLM client, so no
real API key or provider request is needed.
