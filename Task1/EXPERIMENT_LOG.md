# Experiment log

The evaluation runner records each completed run in `results/experiment_log.jsonl`,
including its configuration, four RAGAS metrics, and the per-question results file.
No scores are recorded here until a run has completed; values must not be estimated
or filled in by hand.

| Run | Configuration / change | Faithfulness | Answer relevancy | Context precision | Context recall | Outcome |
|---|---|---:|---:|---:|---:|---|
| Baseline | 900-character chunks; dense/keyword weight 0.50; baseline prompt | Pending API evaluation | Pending | Pending | Pending | Not run |
| Candidate | FAQ-aware chunks up to 320 characters; dense/keyword weight 0.75; grounded-v2 prompt | Pending API evaluation | Pending | Pending | Pending | Not run |

Run both configurations with `python -m leave_rag.evaluate --experiment both`.
If faithfulness is at or below 0.85, inspect the candidate's per-question CSV,
adjust chunk size, hybrid weight, or prompt, and rerun the candidate. Keep every
run in the JSONL log so the before/after comparison remains traceable.
