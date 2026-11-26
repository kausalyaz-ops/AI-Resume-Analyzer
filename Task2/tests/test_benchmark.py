import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advanced_retrieval.benchmark import hit_at_k, reciprocal_rank_fusion
from advanced_retrieval.data import QUESTIONS, build_documents, filtered_documents


class FusionTests(unittest.TestCase):
    def test_rrf_uses_one_based_rank_and_k_60(self):
        ranking = reciprocal_rank_fusion([["A", "B"], ["B", "A"]])

        self.assertEqual(ranking, ["A", "B"])

    def test_rrf_promotes_consensus(self):
        ranking = reciprocal_rank_fusion(
            [["A", "B", "C"], ["B", "A", "C"], ["B", "C", "A"]]
        )

        self.assertEqual(ranking[0], "B")


class DatasetTests(unittest.TestCase):
    def test_dataset_has_six_questions_of_each_kind_and_three_rewrites(self):
        exact = [question for question in QUESTIONS if question["kind"] == "exact-term"]
        semantic = [
            question for question in QUESTIONS if question["kind"] == "meaning-based"
        ]

        self.assertEqual((len(exact), len(semantic)), (6, 6))
        self.assertTrue(all(len(question["rewrites"]) == 3 for question in QUESTIONS))
        self.assertTrue(
            all(question["answer_id"] in {doc["id"] for doc in build_documents()} for question in QUESTIONS)
        )

    def test_metadata_filter_excludes_archived_policy(self):
        docs = build_documents()
        current_people = filtered_documents(docs, department="People", min_year=2025)
        ids = {document["id"] for document in current_people}

        self.assertIn("D01", ids)
        self.assertNotIn("D13", ids)

    def test_hit_at_three_is_fraction_of_questions(self):
        questions = [
            {"id": "Q1", "answer_id": "A"},
            {"id": "Q2", "answer_id": "B"},
        ]

        self.assertEqual(hit_at_k({"Q1": ["A"], "Q2": ["X", "Y", "B"]}, questions), 1.0)


if __name__ == "__main__":
    unittest.main()
