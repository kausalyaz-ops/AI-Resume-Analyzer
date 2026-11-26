# Task4: Search API, Evaluation, and RAGAS

This folder retains the Week 6 search API and chunk-size evaluation and adds the
Week 7 golden-dataset RAGAS experiment.

## Search API (Week 6)

Install dependencies into the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\Task4\requirements.txt
```

Set an API key before starting the server; protected endpoints expect it in
the `X-API-Key` header:

```powershell
$env:SEARCH_API_KEY = "replace-with-a-private-key"
.\.venv\Scripts\python.exe -m uvicorn Task4.search_api:app --reload
```

`GET /health` is public. `POST /search` accepts `query`, `top_k` (1-20), and
optional `doc_type` and `min_score`. `POST /documents` accepts a multipart
`file` upload in PDF, DOCX, or TXT format. The embedding model and starter
documents are loaded once when the application starts.

Run the 15-query chunk-size comparison:

```powershell
.\.venv\Scripts\python.exe .\Task4\evaluate_search.py
```

Run the Week 6 API tests:

```powershell
.\.venv\Scripts\python.exe -m pytest .\Task4\test_search_api.py -q
```

## Golden Dataset and RAGAS (Week 7)

The Week 7 project evaluates a retrieval-augmented Q&A pipeline against 15 labeled
questions based on the supplied Employee Leave Policy PDF.

### Dataset

`data/golden.jsonl` has 15 records:

- 8 simple questions answered by one FAQ chunk.
- 4 multi-chunk questions whose answers combine two FAQ chunks.
- 3 unanswerable questions with related source/page metadata but no policy answer.

Each record contains `question`, reference `answer`, `source`, `page`,
`source_chunk_ids`, `category`, and `answerable`.

### Setup and evaluation

Requires Python 3.10+ and OpenAI API access for embeddings, answer generation, and
RAGAS scoring.

```powershell
cd Task4
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then run:

```powershell
$env:PYTHONPATH = "src"
python -m golden_rag.evaluate
```

The run processes all 15 questions before and after the change and scores
faithfulness, answer relevancy, context precision, and context recall with RAGAS.
It writes per-question answers, retrieved source IDs, aggregate metrics, a
before/after comparison, a failure classification, and an append-only experiment
log under `results/`. Results depend on model versions and are not pre-filled
with the assignment's illustrative values.

### Failure analysis and one improvement

The baseline retrieves the top one hybrid-ranked chunk. The evaluator selects
the three lowest-faithfulness baseline questions and classifies each as a
retrieval failure if one or more expected source chunks are absent, otherwise
as a generation failure.

The single candidate change is increasing retrieval `top_k` from 1 to 3; the
prompt and hybrid weighting remain fixed. This targets missing evidence in
multi-chunk questions. Check the generated failure report to see whether that
change addressed the observed low-scoring questions. The target is faithfulness
**above 0.85**; do not claim it was met until the evaluation has run.

### Validation and business summary

Run offline checks without API calls:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

See [BUSINESS_SUMMARY.md](BUSINESS_SUMMARY.md) for a half-page business
interpretation and the pending-results caveat.
