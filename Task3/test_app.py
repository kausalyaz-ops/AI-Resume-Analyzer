import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import app


def make_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class ToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_error_cases_are_returned_with_call_ids(self) -> None:
        cases = [
            make_tool_call("call-unknown-order", "get_order_status", '{"order_id":"9999"}'),
            make_tool_call("call-invalid-argument", "get_customer", '{"customer_id":"bad"}'),
            make_tool_call("call-invalid-json", "calculate_discount", "{"),
            make_tool_call("call-unknown-tool", "delete_customer", "{}"),
        ]
        results = await app.execute_tool_calls(cases)

        self.assertEqual(
            [result["tool_call_id"] for result in results],
            [call.id for call in cases],
        )
        errors = [json.loads(result["content"])["error"] for result in results]
        self.assertEqual(errors[0], "Order 9999 not found")
        self.assertIn("positive integer", errors[1])
        self.assertIn("Expecting property name", errors[2])
        self.assertEqual(errors[3], "Unknown tool: delete_customer")

    async def test_valid_tools_return_structured_results(self) -> None:
        results = await app.execute_tool_calls(
            [
                make_tool_call("order", "get_order_status", '{"order_id":"1001"}'),
                make_tool_call("discount", "calculate_discount", '{"amount":100,"discount_percent":20}'),
            ]
        )
        self.assertEqual(json.loads(results[0]["content"])["status"], "shipped")
        self.assertEqual(
            json.loads(results[1]["content"]),
            {"discount": 20.0, "final_price": 80.0},
        )

    async def test_all_calls_in_round_finish_and_preserve_ids(self) -> None:
        calls = [
            make_tool_call("one", "get_order_status", '{"order_id":"1001"}'),
            make_tool_call("two", "get_customer", '{"customer_id":2}'),
            make_tool_call(
                "three",
                "calculate_discount",
                '{"amount":50,"discount_percent":10}',
            ),
        ]
        class ToolLoopCompletions:
            def __init__(self) -> None:
                self.request_count = 0

            async def create(self, **kwargs):
                if not isinstance(kwargs.get("messages"), list):
                    raise AssertionError("tool loop must send message history")
                self.request_count += 1
                if self.request_count == 1:
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    role="assistant",
                                    content=None,
                                    tool_calls=calls,
                                )
                            )
                        ]
                    )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                role="assistant",
                                content="Done",
                                tool_calls=None,
                            )
                        )
                    ]
                )

        completions = ToolLoopCompletions()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        messages = [{"role": "user", "content": "Check these three things"}]
        with patch("builtins.print") as print_mock:
            result = await app.run_tool_loop(client, messages)

        print_mock.assert_called_once_with("Tool calls in one round: 3")
        self.assertEqual(
            [item["tool_call_id"] for item in result["tool_results"]],
            ["one", "two", "three"],
        )
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(len([message for message in messages if message["role"] == "tool"]), 3)


class FakeSummarizer:
    async def __call__(self, older_messages):
        text = " ".join(str(message.get("content", "")) for message in older_messages)
        if "ORBIT-73" in text:
            return "The project code to remember is ORBIT-73."
        return "Earlier conversation covered customer-support practices."


class FakeCompletions:
    def __init__(self) -> None:
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs["messages"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="ORBIT-73",
                        tool_calls=None,
                    )
                )
            ]
        )


class FakeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions())


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_stateless_calls_send_no_prior_history(self) -> None:
        client = FakeClient()
        await app.prove_stateless(client)
        requests = client.chat.completions.requests
        self.assertEqual([len(request) for request in requests], [1, 1])
        self.assertEqual(requests[0][0]["content"], "Remember the phrase amber-orbit-42.")
        self.assertNotIn("amber-orbit-42", json.dumps(requests[1]))

    async def test_fifteen_turn_window_summarizes_and_preserves_early_fact(self) -> None:
        client = FakeClient()
        conversation = app.Conversation(
            client,
            history_token_budget=900,
            summarizer=FakeSummarizer(),
        )
        compactions = []
        for turn in range(1, 16):
            if turn == 1:
                prompt = "Remember the early project code ORBIT-73."
            elif turn == 15:
                prompt = "What was the early project code?"
            else:
                prompt = f"Turn {turn}: " + (
                    "Explain customer support clearly. " * 60
                )
            await conversation.send(prompt)
            compactions.append(conversation.last_compaction)

        self.assertLessEqual(conversation.history_tokens(), 900)
        self.assertTrue(any(item is not None for item in compactions))
        self.assertTrue(any("ORBIT-73" in str(message) for message in conversation.messages))
        self.assertTrue(
            any("ORBIT-73" in json.dumps(request) for request in client.chat.completions.requests)
        )
        self.assertIn(
            "ORBIT-73", json.dumps(client.chat.completions.requests[-1])
        )


if __name__ == "__main__":
    unittest.main()
