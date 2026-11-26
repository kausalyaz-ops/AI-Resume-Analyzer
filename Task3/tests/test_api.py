import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient

from citations_rag.app import app


class AskEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_api_key_is_required(self):
        with patch.dict(os.environ, {"TASK3_API_KEY": "test-secret"}, clear=False):
            response = self.client.post(
                "/ask",
                json={"question": "How many Annual Leave days are provided?"},
            )

        self.assertEqual(response.status_code, 401)

    def test_no_matching_source_returns_clear_404(self):
        with patch.dict(os.environ, {"TASK3_API_KEY": "test-secret"}, clear=False):
            response = self.client.post(
                "/ask",
                headers={"X-API-Key": "test-secret"},
                json={"question": "What is the sabbatical relocation benefit?"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertIn("No relevant policy source", response.json()["detail"])

    def test_success_includes_answer_sources_and_validation(self):
        answer = (
            "Employees are entitled to 12 days of Annual Leave per year. "
            "[Source: Employee Leave Policy Q&A.pdf, Page 1]"
        )
        with (
            patch.dict(
                os.environ,
                {"TASK3_API_KEY": "test-secret", "OPENAI_API_KEY": "test-openai"},
                clear=False,
            ),
            patch("citations_rag.app.generate_answer", return_value=answer),
        ):
            response = self.client.post(
                "/ask",
                headers={"X-API-Key": "test-secret"},
                json={"question": "How many Annual Leave days are provided?"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["answer"], answer)
        self.assertEqual(
            payload["sources"][0]["citation"],
            "[Source: Employee Leave Policy Q&A.pdf, Page 1]",
        )
        self.assertTrue(payload["citation_validation"]["valid"])


if __name__ == "__main__":
    unittest.main()
