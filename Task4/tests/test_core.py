import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from golden_rag.core import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    RagConfig,
    extract_chunks,
    load_golden,
)
from golden_rag.evaluate import classify_worst_questions


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class GoldenDatasetTests(unittest.TestCase):
    def test_dataset_has_required_question_mix_and_provenance(self):
        questions = load_golden()

        self.assertEqual(len(questions), 15)
        self.assertEqual(
            {category: sum(row["category"] == category for row in questions)
             for category in ("simple", "multi_chunk", "unanswerable")},
            {"simple": 8, "multi_chunk": 4, "unanswerable": 3},
        )
        self.assertTrue(all(row["answer"] and row["source"] and row["page"] for row in questions))
        self.assertTrue(all(len(row["source_chunk_ids"]) >= 2 for row in questions if row["category"] == "multi_chunk"))

    def test_pdf_extraction_generates_golden_chunk_ids_and_page_metadata(self):
        chunks = extract_chunks()

        self.assertEqual(len(chunks), 10)
        self.assertEqual(
            [chunk.chunk_id for chunk in chunks],
            [f"p1-faq{index:02}" for index in range(1, 11)],
        )
        self.assertTrue(all(chunk.source == "Employee Leave Policy Q&A.pdf" for chunk in chunks))
        self.assertTrue(all(chunk.page == 1 for chunk in chunks))
        chunk_ids = {chunk.chunk_id for chunk in chunks}
        self.assertTrue(
            all(
                set(question["source_chunk_ids"]).issubset(chunk_ids)
                for question in load_golden()
            )
        )

    def test_top_k_is_the_only_baseline_to_candidate_retrieval_change(self):
        self.assertEqual(BASELINE_CONFIG.top_k, 1)
        self.assertEqual(CANDIDATE_CONFIG.top_k, 3)
        self.assertEqual(BASELINE_CONFIG.hybrid_weight, CANDIDATE_CONFIG.hybrid_weight)

    def test_invalid_rag_config_is_rejected(self):
        with self.assertRaises(ValueError):
            RagConfig(top_k=0)


class FailureAnalysisTests(unittest.TestCase):
    def test_lowest_faithfulness_questions_are_classified_by_source_coverage(self):
        questions = [
            {"id": "Q1", "answerable": True},
            {"id": "Q2", "answerable": True},
            {"id": "Q3", "answerable": False},
            {"id": "Q4", "answerable": True},
        ]
        baseline = {
            "details": [
                {
                    "id": "Q1",
                    "question": "first",
                    "faithfulness": 0.9,
                    "missing_source_chunk_ids": [],
                },
                {
                    "id": "Q2",
                    "question": "second",
                    "faithfulness": 0.2,
                    "missing_source_chunk_ids": ["chunk-b"],
                },
                {
                    "id": "Q3",
                    "question": "third",
                    "faithfulness": 0.3,
                    "missing_source_chunk_ids": [],
                },
                {
                    "id": "Q4",
                    "question": "fourth",
                    "faithfulness": 0.1,
                    "missing_source_chunk_ids": ["chunk-d"],
                },
            ]
        }

        failures = classify_worst_questions(baseline, questions)

        self.assertEqual([item["id"] for item in failures], ["Q4", "Q2", "Q3"])
        self.assertEqual(
            [item["failure_type"] for item in failures],
            ["retrieval", "retrieval", "generation"],
        )


if __name__ == "__main__":
    unittest.main()
