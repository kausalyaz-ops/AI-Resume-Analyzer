from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from leave_rag.core import (
    BASELINE_CONFIG,
    DEFAULT_SOURCE,
    TUNED_CONFIG,
    LeavePolicyRag,
    RagConfig,
)
from leave_rag.dataset import load_golden_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def _run_experiment(name: str, config: RagConfig, source: Path) -> dict[str, Any]:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in Task1/.env before evaluation.")

    golden = load_golden_dataset()
    rag = LeavePolicyRag(config=config, pdf_path=source)
    evaluation_rows: list[dict[str, Any]] = []
    question_ids: list[str] = []
    for row in golden:
        answer, contexts = rag.answer(row["question"])
        question_ids.append(row["id"])
        evaluation_rows.append(
            {
                "question": row["question"],
                "answer": answer,
                "contexts": [chunk.text for chunk in contexts],
                "ground_truth": row["ground_truth"],
            }
        )

    dataset = Dataset.from_list(evaluation_rows)
    scorer_llm = ChatOpenAI(
        model=os.getenv("RAGAS_EVALUATION_MODEL", config.chat_model),
        temperature=0,
    )
    scorer_embeddings = OpenAIEmbeddings(model=config.embedding_model)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=scorer_llm,
        embeddings=scorer_embeddings,
    )
    per_question = result.to_pandas()
    metrics = {
        metric: float(per_question[metric].mean())
        for metric in METRIC_NAMES
        if metric in per_question
    }
    per_question.insert(0, "question_id", question_ids)

    RESULTS_DIR.mkdir(exist_ok=True)
    per_question_path = RESULTS_DIR / f"{name}_per_question.csv"
    per_question.to_csv(per_question_path, index=False)
    record = {
        "experiment": name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "hybrid_weight": config.hybrid_weight,
            "top_k": config.top_k,
            "prompt_version": config.prompt_version,
            "chat_model": config.chat_model,
            "embedding_model": config.embedding_model,
        },
        "metrics": metrics,
        "faithfulness_target": 0.85,
        "below_faithfulness_target": metrics.get("faithfulness", 0) <= 0.85,
        "per_question_csv": str(per_question_path.relative_to(PROJECT_ROOT)),
    }
    (RESULTS_DIR / f"{name}_metrics.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    with (RESULTS_DIR / "experiment_log.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")

    if record["below_faithfulness_target"]:
        print(f"\n{ name }: faithfulness is not above 0.85.")
        print(f"Inspect per-question results at {per_question_path}")
        faithfulness_column = next(
            (column for column in per_question.columns if "faithfulness" in column.lower()),
            None,
        )
        if faithfulness_column:
            failures = per_question[
                per_question[faithfulness_column].fillna(0) <= 0.85
            ]
            print("Questions at or below target:", ", ".join(failures["question_id"]))
    return record


def _print_comparison(records: list[dict[str, Any]]) -> None:
    by_name = {record["experiment"]: record["metrics"] for record in records}
    print("\n| RAGAS metric | Before (baseline) | After (candidate) |")
    print("|---|---:|---:|")
    for metric in METRIC_NAMES:
        before = by_name.get("baseline", {}).get(metric)
        after = by_name.get("candidate", {}).get(metric)
        before_text = f"{before:.4f}" if before is not None else "not run"
        after_text = f"{after:.4f}" if after is not None else "not run"
        print(f"| {metric} | {before_text} | {after_text} |")

    if "baseline" in by_name and "candidate" in by_name:
        RESULTS_DIR.mkdir(exist_ok=True)
        comparison = {
            metric: {
                "before": by_name["baseline"].get(metric),
                "after": by_name["candidate"].get(metric),
            }
            for metric in METRIC_NAMES
        }
        (RESULTS_DIR / "before_after.json").write_text(
            json.dumps(comparison, indent=2), encoding="utf-8"
        )


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run the 20-question RAGAS evaluation.")
    parser.add_argument(
        "--experiment",
        choices=("baseline", "candidate", "both"),
        default="both",
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--hybrid-weight", type=float)
    args = parser.parse_args()

    chat_model = os.getenv("OPENAI_CHAT_MODEL", TUNED_CONFIG.chat_model)
    embedding_model = os.getenv(
        "OPENAI_EMBEDDING_MODEL", TUNED_CONFIG.embedding_model
    )
    configs = {
        "baseline": BASELINE_CONFIG,
        "candidate": TUNED_CONFIG,
    }
    names = ("baseline", "candidate") if args.experiment == "both" else (args.experiment,)
    records: list[dict[str, Any]] = []
    for name in names:
        config = configs[name]
        if name == "candidate":
            config = RagConfig(
                chunk_size=(
                    args.chunk_size
                    if args.chunk_size is not None
                    else config.chunk_size
                ),
                chunk_overlap=(
                    args.chunk_overlap
                    if args.chunk_overlap is not None
                    else config.chunk_overlap
                ),
                hybrid_weight=(
                    args.hybrid_weight
                    if args.hybrid_weight is not None
                    else config.hybrid_weight
                ),
                top_k=config.top_k,
                prompt_version=config.prompt_version,
                chat_model=chat_model,
                embedding_model=embedding_model,
            )
        else:
            config = RagConfig(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                hybrid_weight=config.hybrid_weight,
                top_k=config.top_k,
                prompt_version=config.prompt_version,
                chat_model=chat_model,
                embedding_model=embedding_model,
            )
        records.append(_run_experiment(name, config, args.source))
    _print_comparison(records)


if __name__ == "__main__":
    main()
