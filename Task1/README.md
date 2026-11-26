# Employee Leave Policy Q&A

A small RAG question-answering project over the supplied employee leave policy PDF.
It combines OpenAI embeddings with BM25 keyword retrieval and evaluates generated
answers against a 20-question golden dataset using RAGAS.

## Architecture

1. `Employee Leave Policy Q&A.pdf` is the source of truth; `pypdf` extracts its text.
2. FAQ-aware chunking keeps each question and answer together. The fallback splitter
   handles documents without the source's Q&A format.
3. Retrieval combines dense cosine similarity and BM25 keyword scores. The
   `hybrid_weight` controls the dense score's contribution.
4. The chat model answers from retrieved excerpts only. The candidate prompt asks
   the model to abstain when the policy does not say and cite excerpt IDs.
5. RAGAS evaluates faithfulness, answer relevancy, context precision, and context
   recall on all 20 golden questions.

## Setup

Requires Python 3.10 or later and an OpenAI API key with access to the configured
chat and embedding models.

```powershell
cd Task1
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your key to `.env` as `OPENAI_API_KEY=...`. Never commit `.env` or share its
contents. Override model names in `.env` if your account uses different models.

Run the Q&A/evaluation workflow:

```powershell
$env:PYTHONPATH = "src"
python -m leave_rag.evaluate --experiment both
```

To retest a candidate after examining failures:

```powershell
python -m leave_rag.evaluate --experiment candidate --chunk-size 280 --hybrid-weight 0.8
```

Each run writes aggregate metrics to `results/<run>_metrics.json`, per-question
results to `results/<run>_per_question.csv`, and an append-only record to
`results/experiment_log.jsonl`. Running both variants prints and saves a
before/after table at `results/before_after.json`. The evaluator reports question
IDs with faithfulness at or below 0.85 so those examples can guide the next change.

Offline checks (do not call OpenAI):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## Evaluation results

The target is **faithfulness > 0.85**. No RAGAS values are claimed in this
submission until the evaluation is run with an API key. Run `--experiment both`
to populate the table and experiment log.

| RAGAS metric | Before (baseline) | After (candidate) |
|---|---:|---:|
| Faithfulness | Pending evaluation | Pending evaluation |
| Answer relevancy | Pending evaluation | Pending evaluation |
| Context precision | Pending evaluation | Pending evaluation |
| Context recall | Pending evaluation | Pending evaluation |

The candidate changes chunk size, dense-vs-keyword weighting, and grounding
instructions. Whether these changes improve the target is an empirical question;
review the per-question CSV and repeat candidate runs if faithfulness is not above
0.85. See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for the initial experiment plan.

## Limitations

- The PDF is a short FAQ, not a complete HR policy. The assistant must not treat
  missing rules as policy; the source itself says carry-forward follows company
  policy without defining the detailed conditions.
- OpenAI API access is required for generation, embeddings, and RAGAS scoring.
  Model responses and scores can vary, and evaluation incurs API cost.
- The 20 questions are a small, source-specific golden set. They do not establish
  performance on other policies, languages, or real employee queries.
- The candidate uses a simple hybrid retriever and does not include a learned
  cross-encoder reranker. The one-page source makes that extra dependency
  unnecessary until measured retrieval errors justify it.

## Seven-minute demo outline

1. **0:00–0:45 — Problem and source:** Explain employee policy Q&A and the PDF.
2. **0:45–1:45 — Architecture:** Show extraction, FAQ-aware chunking, hybrid
   retrieval, and grounded response generation.
3. **1:45–2:30 — Golden set:** Show the 20 questions and source-based expected answers.
4. **2:30–3:30 — Baseline:** Run the baseline evaluation and explain the four metrics.
5. **3:30–4:45 — Improvement:** Compare the candidate settings and inspect low-
   faithfulness questions in the per-question CSV.
6. **4:45–5:45 — Results:** Present the generated before/after metric table and
   explain whether faithfulness exceeded 0.85. Do not present pending values as scores.
7. **5:45–7:00 — Limitations and delivery:** Note API/source constraints, discuss
   next steps, and show the PR after it has been opened and reviewed.

## Delivery checklist

- Run both evaluations and retain `results/experiment_log.jsonl` and the final
  metrics/results files.
- Add this folder to the course repository, open a PR, and merge it after review.
- Present the seven-minute demo using the outline above.
- See [CLIENT_SUMMARY.md](CLIENT_SUMMARY.md) for the business-oriented explanation.
