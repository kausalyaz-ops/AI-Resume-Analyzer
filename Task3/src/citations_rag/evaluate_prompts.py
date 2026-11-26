from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from citations_rag.core import (
    DEFAULT_PDF,
    PROMPTS,
    SourceChunk,
    generate_answer,
    retrieve,
    validate_citations,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = PROJECT_ROOT / "data" / "golden_questions.json"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    questions = json.loads(path.read_text(encoding="utf-8"))
    if len(questions) != 10:
        raise ValueError(f"Expected 10 evaluation questions; found {len(questions)}.")
    if sum(bool(item["unanswerable"]) for item in questions) != 3:
        raise ValueError("The evaluation set must contain exactly 3 unanswerable questions.")
    return questions


def judge_hallucination(
    question: str,
    answer: str,
    chunks: list[SourceChunk],
    unanswerable: bool,
    model: str,
) -> dict[str, Any]:
    client = OpenAI()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict factuality evaluator. Determine whether the "
                    "answer contains any factual claim not supported by the supplied "
                    "context. If the question is unanswerable and the answer invents "
                    "an answer instead of acknowledging the missing information, "
                    "count that as hallucination. Return JSON with keys "
                    "'hallucinated' (boolean) and 'reason' (string)."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question,
                        "answer": answer,
                        "question_is_unanswerable": unanswerable,
                        "retrieved_context": [
                            {"citation": chunk.citation, "text": chunk.text}
                            for chunk in chunks
                        ],
                    }
                ),
            },
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The factuality judge returned an empty response.")
    verdict = json.loads(content)
    if not isinstance(verdict.get("hallucinated"), bool):
        raise ValueError(f"Malformed factuality judgment: {content}")
    return verdict


def run(model: str, judge_model: str, pdf_path: Path) -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in Task3/.env before evaluation.")

    from citations_rag.core import extract_chunks

    chunks = extract_chunks(pdf_path)
    questions = load_questions()
    results: list[dict[str, Any]] = []
    manual_rows: list[dict[str, str]] = []

    for prompt_version in PROMPTS:
        hallucination_count = 0
        for question in questions:
            retrieved = retrieve(question["question"], chunks)
            if retrieved:
                answer = generate_answer(
                    question["question"], retrieved, prompt_version, model
                )
            else:
                answer = "I don't know; I could not find a relevant policy source."
            verdict = judge_hallucination(
                question["question"],
                answer,
                retrieved,
                question["unanswerable"],
                judge_model,
            )
            citation_check = validate_citations(answer, retrieved)
            hallucination_count += int(verdict["hallucinated"])
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "prompt_version": prompt_version,
                "question_id": question["id"],
                "question": question["question"],
                "unanswerable": question["unanswerable"],
                "answer": answer,
                "sources": [chunk.citation for chunk in retrieved],
                "hallucinated": verdict["hallucinated"],
                "judge_reason": verdict.get("reason", ""),
                "citation_validation": citation_check,
            }
            results.append(record)
            if prompt_version == "v3" and not question["unanswerable"] and len(manual_rows) < 5:
                manual_rows.append(
                    {
                        "question_id": question["id"],
                        "question": question["question"],
                        "answer": answer,
                        "retrieved_sources": " | ".join(chunk.citation for chunk in retrieved),
                        "claims": "",
                        "supported_claims": "",
                        "unsupported_claims": "",
                        "reviewer_notes": "",
                    }
                )
        print(f"Prompt {prompt_version}: {hallucination_count} hallucinated")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "prompt_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    with (RESULTS_DIR / "prompt_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    with (RESULTS_DIR / "manual_faithfulness_review.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        fieldnames = [
            "question_id",
            "question",
            "answer",
            "retrieved_sources",
            "claims",
            "supported_claims",
            "unsupported_claims",
            "reviewer_notes",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manual_rows)
    print(f"\nSaved prompt details and citation checks to {RESULTS_DIR}.")
    print("Review the five v3 answers claim-by-claim in manual_faithfulness_review.csv.")


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Compare three grounded-answer prompts.")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument(
        "--judge-model", default=os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_PDF)
    args = parser.parse_args()
    run(args.model, args.judge_model, args.source)


if __name__ == "__main__":
    main()
