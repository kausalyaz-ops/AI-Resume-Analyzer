import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leave_rag.core import RagConfig, _bm25_scores, chunk_text
from leave_rag.dataset import load_golden_dataset


class ChunkingTests(unittest.TestCase):
    def test_faq_question_and_answer_stay_in_same_chunk(self):
        source = "Q: How many days?\nA: Twelve days.\nQ: Who approves?\nA: A supervisor."
        chunks = chunk_text(source, chunk_size=20)

        self.assertEqual(len(chunks), 2)
        self.assertIn("How many days?", chunks[0].text)
        self.assertIn("Twelve days.", chunks[0].text)
        self.assertIn("Who approves?", chunks[1].text)
        self.assertIn("A supervisor.", chunks[1].text)

    def test_plain_text_chunks_respect_size_and_overlap(self):
        chunks = chunk_text("abcdefghij", chunk_size=4, chunk_overlap=1)

        self.assertEqual([chunk.text for chunk in chunks], ["abcd", "defg", "ghij"])

    def test_invalid_hybrid_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            RagConfig(hybrid_weight=1.1)

    def test_overlap_must_be_smaller_than_chunk_size(self):
        with self.assertRaises(ValueError):
            RagConfig(chunk_size=20, chunk_overlap=20)


class EvaluationDataTests(unittest.TestCase):
    def test_golden_dataset_has_twenty_complete_questions(self):
        questions = load_golden_dataset()

        self.assertEqual(len(questions), 20)
        self.assertEqual(len({item["id"] for item in questions}), 20)
        self.assertTrue(all(item["question"] and item["ground_truth"] for item in questions))

    def test_bm25_prefers_relevant_policy_chunk(self):
        scores = _bm25_scores(
            "annual leave days",
            ["Sick Leave is ten days.", "Annual Leave is twelve days."],
        )

        self.assertGreater(scores[1], scores[0])


if __name__ == "__main__":
    unittest.main()
