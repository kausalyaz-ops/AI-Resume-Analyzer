# Task3: Citations and Hallucination Control

This project uses the supplied employee leave-policy PDF to test citation-grounded
answers, citation validation, three prompt variants, manual claim review, and a
protected `POST /ask` endpoint.

## Setup

Requires Python 3.10+ and an OpenAI API key. Model requests include retrieved
policy text; use only with documents approved for your configured provider.

```powershell
cd Task3
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` and a private, long random `TASK3_API_KEY` in `.env`. Never
commit `.env`. Optionally set `OPENAI_MODEL` and `JUDGE_MODEL`.

Run the prompt experiment:

```powershell
$env:PYTHONPATH = "src"
python -m citations_rag.evaluate_prompts
```

The evaluator uses 10 questions (7 answerable, 3 deliberately unanswerable),
records all 30 answers, retrieved excerpts, citation checks, and factuality-judge
verdicts. It prints the hallucination count for each prompt and writes
`results/prompt_comparison.json` and `results/prompt_comparison.csv`. These are
model-judged results, not hand-entered or predicted scores. Results can vary
between model runs and incur API costs.

For five v3 answers, the run creates
`results/manual_faithfulness_review.csv`. Split each answer into factual claims,
compare every claim with its cited/retrieved excerpt, and fill in the claims,
supported/unsupported counts, and reviewer notes. The separate
`data/manual_faithfulness.csv` contains five sample policy claims manually checked
against the supplied PDF; these example checks are not a substitute for reviewing
the generated answers.

Offline tests (no API calls):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## Citation and prompt behavior

Each extracted Q&A pair becomes a page-scoped source chunk. Context is formatted
as `[Source: Employee Leave Policy Q&A.pdf, Page 1]` followed by the excerpt.
Prompt v1 is basic; v2 explicitly restricts answers to context; v3 also requires
citations after every factual sentence and an explicit abstention when unsupported.

Every answer is parsed for `[Source: file.pdf, Page n]` citations. A citation is
flagged if its filename/page pair is not among the chunks retrieved for that
answer. Factual sentences without citations are separately flagged. A citation
being valid confirms only that the cited page was retrieved; it does not prove
the claim is supported. The evaluation therefore also uses a separate factuality
judge and provides a manual claim-by-claim review sheet.

The question set and experiment are under `data/`. The example assignment output
is illustrative only; run the evaluator for actual counts.

## Protected API

Start the service from the Task3 folder:

```powershell
$env:PYTHONPATH = "src"
uvicorn citations_rag.app:app --host 127.0.0.1 --port 8000
```

Call the endpoint with a JSON question and the shared secret in `X-API-Key`:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/ask `
  -Headers @{ "X-API-Key" = "your-TASK3_API_KEY" } `
  -ContentType "application/json" `
  -Body '{"question":"How many Annual Leave days are provided each year?"}'
```

Success returns `answer`, page-level `sources`, and `citation_validation`. Missing
or invalid caller keys return HTTP 401; missing server key configuration or
OpenAI configuration returns HTTP 503; a query with no matching source returns
HTTP 404 with a clear error message. The API returns sources alongside the answer
so clients can inspect the policy evidence.

## Limitations

The source is a short FAQ; it does not specify every HR rule. The built-in
retriever is lightweight lexical ranking, so paraphrase-heavy questions may fail
to retrieve the best excerpt. The factuality judge can make mistakes and is not
a replacement for the five-answer manual review. A citation pointing at a
retrieved page is not, by itself, proof that the cited text entails the claim.
