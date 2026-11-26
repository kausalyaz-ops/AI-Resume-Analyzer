import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from citations_rag.core import SourceChunk, format_context, retrieve, validate_citations


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.chunk = SourceChunk(
            text="Employees receive 12 Annual Leave days per year.",
            filename="Employee Leave Policy Q&A.pdf",
            page=1,
        )

    def test_valid_source_page_citation_is_accepted(self):
        answer = (
            "Employees receive 12 Annual Leave days per year. "
            "[Source: Employee Leave Policy Q&A.pdf, Page 1]"
        )

        validation = validate_citations(answer, [self.chunk])

        self.assertTrue(validation["valid"])
        self.assertEqual(len(validation["citations"]), 1)

    def test_citation_not_in_retrieved_chunks_is_flagged(self):
        answer = "The limit is 20 days. [Source: other.pdf, Page 4]"

        validation = validate_citations(answer, [self.chunk])

        self.assertFalse(validation["valid"])
        self.assertEqual(len(validation["invalid_citations"]), 1)

    def test_factual_sentence_without_citation_is_flagged(self):
        validation = validate_citations("Employees receive 12 days.", [self.chunk])

        self.assertEqual(validation["uncited_facts"], ["Employees receive 12 days."])

    def test_abstention_does_not_require_a_citation(self):
        validation = validate_citations("I don't know; the policy does not specify.", [])

        self.assertTrue(validation["valid"])

    def test_context_uses_required_source_and_page_format(self):
        self.assertTrue(
            format_context([self.chunk]).startswith(
                "[Source: Employee Leave Policy Q&A.pdf, Page 1]"
            )
        )


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            SourceChunk(
                "Question: Annual leave?\nAnswer: 12 days.",
                "policy.pdf",
                1,
            ),
            SourceChunk(
                "Question: Sick leave?\nAnswer: 10 days.",
                "policy.pdf",
                1,
            ),
        ]

    def test_retrieval_returns_matching_source(self):
        results = retrieve("How many annual leave days?", self.chunks)

        self.assertEqual(results[0].text, self.chunks[0].text)

    def test_unmatched_question_returns_no_sources(self):
        self.assertEqual(retrieve("What is the sabbatical policy?", self.chunks), [])


if __name__ == "__main__":
    unittest.main()
