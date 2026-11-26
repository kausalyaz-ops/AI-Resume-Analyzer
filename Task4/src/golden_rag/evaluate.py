from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from golden_rag.core import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    DEFAULT_GOLDEN,
    DEFAULT_SOURCE,
    Chunk,
    PolicyRag,
    RagConfig,
    extract_chunks,
    load_golden,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def _to_ragas_dataset(rows: list[dict[str, Any]]) -> Any:
    from ragas import EvaluationDataset

    return EvaluationDataset.from_list(
        [
            {
                "user_input": row["question"],
                "response": row["answer"],
                "retrieved_contexts": row["contexts"],
                "reference": row["ground_truth"],
            }
            for row in rows
        ]
    )


def _score(
    rows: list[dict[str, Any]], evaluation_model: str, embedding_model: str
) -> tuple[dict[str, float | None], Any]:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    result = evaluate(
        _to_ragas_dataset(rows),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ChatOpenAI(model=evaluation_model, temperature=0),
        embeddings=OpenAIEmbeddings(model=embedding_model),
    )
    per_question = result.to_pandas()
    metrics: dict[str, float | None] = {}
    for metric in METRIC_NAMES:
        if metric in per_question:
            values = [
                float(value)
                for value in per_question[metric]
                if value is not None and math.isfinite(float(value))
            ]
            metrics[metric] = sum(values) / len(values) if values else None
    return metrics, per_question


def _evaluate_run(
    name: str,
    config: RagConfig,
    chunks: list[Chunk],
    questions: list[dict[str, Any]],
    evaluation_model: str,
) -> dict[str, Any]:
    rag = PolicyRag(chunks=chunks, config=config)
    rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for question in questions:
        answer, retrieved = rag.answer(question["question"])
        retrieved_ids = [chunk.chunk_id for chunk in retrieved]
        rows.append(
            {
                "question": question["question"],
                "answer": answer,
                "contexts": [chunk.text for chunk in retrieved],
                "ground_truth": question["answer"],
            }
        )
        detail_rows.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "expected_answer": question["answer"],
                "answer": answer,
                "expected_source_chunk_ids": question["source_chunk_ids"],
                "retrieved_source_chunk_ids": retrieved_ids,
                "missing_source_chunk_ids": sorted(
                    set(question["source_chunk_ids"]) - set(retrieved_ids)
                ),
                "source": question["source"],
                "page": question["page"],
            }
        )

    metrics, per_question = _score(
        rows,
        evaluation_model=evaluation_model,
        embedding_model=config.embedding_model,
    )
    for metric in METRIC_NAMES:
        if metric in per_question:
            detail_rows_index = list(per_question[metric])
            for row, value in zip(detail_rows, detail_rows_index):
                score = float(value) if value is not None else float("nan")
                row[metric] = score if math.isfinite(score) else None
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}_questions.json").write_text(
        json.dumps(detail_rows, indent=2), encoding="utf-8"
    )
    return {
        "experiment": name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "top_k": config.top_k,
            "hybrid_weight": config.hybrid_weight,
            "chat_model": config.chat_model,
            "embedding_model": config.embedding_model,
            "system_prompt": "grounded-only-v1",
        },
        "metrics": metrics,
        "details": detail_rows,
    }


def classify_worst_questions(
    baseline: dict[str, Any],
    questions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {question["id"]: question for question in questions}
    ranked = sorted(
        baseline["details"],
        key=lambda row: (
            row.get("faithfulness") is not None,
            row.get("faithfulness") if row.get("faithfulness") is not None else -1.0,
        ),
    )[:3]
    failures: list[dict[str, Any]] = []
    for row in ranked:
        missing = row["missing_source_chunk_ids"]
        failure_type = "retrieval" if missing else "generation"
        question = by_id[row["id"]]
        failures.append(
            {
                "id": row["id"],
                "question": row["question"],
                "faithfulness": row.get("faithfulness"),
                "failure_type": failure_type,
                "reason": (
                    "One or more expected source chunks were not retrieved: "
                    + ", ".join(missing)
                    if missing
                    else (
                        "All expected source chunks were retrieved, so the low "
                        "faithfulness score indicates an answer-generation failure."
                    )
                ),
                "answerable": question["answerable"],
            }
        )
    return failures


def write_comparison(records: list[dict[str, Any]]) -> None:
    by_name = {record["experiment"]: record["metrics"] for record in records}
    print("\n| RAGAS metric | Before | After |")
    print("|---|---:|---:|")
    for metric in METRIC_NAMES:
        before = by_name.get("before", {}).get(metric)
        after = by_name.get("after", {}).get(metric)
        before_text = f"{before:.4f}" if before is not None and math.isfinite(before) else "not measured"
        after_text = f"{after:.4f}" if after is not None and math.isfinite(after) else "not measured"
        print(f"| {metric} | {before_text} | {after_text} |")

    if "before" in by_name and "after" in by_name:
        comparison = {
            metric: {
                "before": by_name["before"].get(metric),
                "after": by_name["after"].get(metric),
            }
            for metric in METRIC_NAMES
        }
        (RESULTS_DIR / "before_after.json").write_text(
            json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8"
        )


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run the 15-question RAGAS evaluation.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--chat-model", default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    )
    parser.add_argument(
        "--evaluation-model",
        default=os.getenv("RAGAS_EVALUATION_MODEL", "gpt-4o-mini"),
    )
    args = parser.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in Task4/.env before evaluation.")

    chunks = extract_chunks(args.source)
    questions = load_golden(args.golden)
    configs = [
        RagConfig(
            top_k=BASELINE_CONFIG.top_k,
            hybrid_weight=BASELINE_CONFIG.hybrid_weight,
            chat_model=args.chat_model,
            embedding_model=args.embedding_model,
        ),
        RagConfig(
            top_k=CANDIDATE_CONFIG.top_k,
            hybrid_weight=CANDIDATE_CONFIG.hybrid_weight,
            chat_model=args.chat_model,
            embedding_model=args.embedding_model,
        ),
    ]

    records: list[dict[str, Any]] = []
    for name, config in zip(("before", "after"), configs):
        print(f"Running {name} evaluation with top_k={config.top_k}...")
        records.append(
            _evaluate_run(name, config, chunks, questions, args.evaluation_model)
        )
        (RESULTS_DIR / f"{name}_metrics.json").write_text(
            json.dumps(
                {
                    "experiment": name,
                    "config": records[-1]["config"],
                    "metrics": records[-1]["metrics"],
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    failures = classify_worst_questions(records[0], questions)
    (RESULTS_DIR / "failure_analysis.json").write_text(
        json.dumps(failures, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (RESULTS_DIR / "experiment_log.jsonl").open("a", encoding="utf-8") as log:
        for record in records:
            log.write(
                json.dumps(
                    {
                        "experiment": record["experiment"],
                        "timestamp_utc": record["timestamp_utc"],
                        "config": record["config"],
                        "metrics": record["metrics"],
                        "fix": (
                            "Increase top_k from 1 to 3 to recover evidence for "
                            "multi-chunk questions."
                            if record["experiment"] == "after"
                            else "Baseline: retrieve top 1 chunk."
                        ),
                    },
                    allow_nan=False,
                )
                + "\n"
            )

    print("\nThree lowest-faithfulness baseline questions:")
    for failure in failures:
        print(
            f"- {failure['id']} ({failure['failure_type']}): "
            f"{failure['reason']}"
        )
    write_comparison(records)
    print("\nTarget: faithfulness > 0.85.")
    print(f"Detailed question results: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
