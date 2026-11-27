import asyncio
import os
import unittest
from unittest.mock import patch

import app


class MockHTTPError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


async def no_wait(_seconds: float) -> None:
    return None


class RetryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.sleep_patch = patch.object(app.call_with_retries.retry, "sleep", no_wait)
        self.sleep_patch.start()
        self.addCleanup(self.sleep_patch.stop)

    async def test_retries_twice_then_succeeds(self) -> None:
        attempts = 0

        async def flaky_operation() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise MockHTTPError(429)
            return "success"

        with self.assertLogs("task2.retries", level="WARNING") as captured:
            result = await app.call_with_retries(flaky_operation)

        self.assertEqual(result, "success")
        self.assertEqual(attempts, 3)
        self.assertIn("Attempt 1 failed (429) -> wait 1 s", captured.output[0])
        self.assertIn("Attempt 2 failed (429) -> wait 2 s", captured.output[1])

    async def test_401_is_not_retried(self) -> None:
        attempts = 0

        async def unauthorized_operation() -> str:
            nonlocal attempts
            attempts += 1
            raise MockHTTPError(401)

        with self.assertRaises(MockHTTPError):
            await app.call_with_retries(unauthorized_operation)

        self.assertEqual(attempts, 1)

    async def test_server_error_is_retryable(self) -> None:
        attempts = 0

        async def flaky_server() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise MockHTTPError(503)
            return "recovered"

        self.assertEqual(await app.call_with_retries(flaky_server), "recovered")
        self.assertEqual(attempts, 2)


class BatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_semaphore_and_partial_failure(self) -> None:
        active = 0
        max_active = 0

        async def fake_ask(prompt: str, _client) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.01)
                if prompt == "fail":
                    raise RuntimeError("mock failure")
                return f"answer: {prompt}"
            finally:
                active -= 1

        questions = ["one", "two", "fail", "four", "five", "six"]
        with patch.object(app, "ask_openai", side_effect=fake_ask):
            results = await app.run_questions(questions, client=object(), concurrency=3)

        self.assertEqual(len(results), len(questions))
        self.assertLessEqual(max_active, 3)
        self.assertIsNotNone(results[2]["error"])
        self.assertEqual(results[0]["answer"], "answer: one")
        self.assertEqual(results[3]["answer"], "answer: four")


class ConfigurationTests(unittest.IsolatedAsyncioTestCase):
    async def test_main_reports_missing_api_key_before_client_creation(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(
                RuntimeError, r"OPENAI_API_KEY is missing.*Task2"
            ):
                await app.main()


if __name__ == "__main__":
    unittest.main()
