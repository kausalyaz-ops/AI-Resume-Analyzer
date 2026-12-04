import unittest

from agent_core import AgentMemory, ToolRegistry, _calculate, run_agent


class AgentCoreTests(unittest.TestCase):
    def test_sales_query_is_parameterized_and_returns_march_amount(self):
        registry = ToolRegistry()
        self.assertEqual(registry.execute("query_sales", '{"month": "March"}'), "482000")
        self.assertTrue(
            registry.execute(
                "query_sales", {"month": "March' OR 1=1 --"}
            ).startswith("ERROR: no sales data found")
        )
        self.assertEqual(registry.execute("query_sales", {"month": "March"}), "482000")

    def test_invalid_json_and_extra_arguments_are_observations(self):
        registry = ToolRegistry()
        self.assertTrue(registry.execute("calculate", "{").startswith("ERROR: invalid JSON arguments:"))
        self.assertTrue(
            registry.execute("calculate", {"expression": "2+2", "extra": "x"}).startswith(
                "ERROR: unexpected argument(s):"
            )
        )

    def test_calculator_accepts_arithmetic_but_not_code(self):
        self.assertEqual(_calculate("482000*0.12"), 57840)
        with self.assertRaises(ValueError):
            _calculate("__import__('os').system('whoami')")

    def test_second_run_retrieves_first_run_memory(self):
        memory = AgentMemory()
        first = run_agent("What were March sales?", memory)
        self.assertEqual(first["steps"][0]["observation"], "482000")
        second = run_agent("Using what you remember about March sales, what is 5% of that?", memory)
        self.assertIn("Relevant memory: March sales were 482000.", str(second["messages"]))
        self.assertEqual(second["steps"][0]["tool"], "calculate")
        self.assertEqual(second["steps"][0]["observation"], "24100")

    def test_tool_failures_are_observations_with_at_most_two_retries(self):
        class FailingRegistry(ToolRegistry):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def execute(self, tool_name, raw_arguments):
                self.calls += 1
                return "ERROR: simulated tool failure"

        registry = FailingRegistry()
        state = run_agent("What were March sales?", AgentMemory(), registry)
        self.assertEqual(registry.calls, 3)
        self.assertEqual(len(state["steps"]), 3)
        self.assertEqual(state["status"], "error")
        self.assertTrue(all(step["observation"].startswith("ERROR:") for step in state["steps"]))

    def test_iteration_and_token_budgets_stop_the_loop(self):
        memory = AgentMemory()
        limited_steps = run_agent(
            "What were March sales and what is 12% of that?",
            memory,
            max_iterations=1,
        )
        self.assertEqual(len(limited_steps["steps"]), 1)
        self.assertEqual(limited_steps["status"], "max_iterations")

        limited_tokens = run_agent("What were March sales?", memory, token_budget=1)
        self.assertEqual(limited_tokens["steps"], [])
        self.assertEqual(limited_tokens["status"], "token_budget")

    def test_demo_goals_use_all_four_tools_and_final_marker(self):
        memory = AgentMemory()
        goals = [
            "What were March sales and what is 12% of that?",
            "Using what you remember about March sales, what is 5% of that?",
            "Search the knowledge base for our refund policy and draft an email "
            "to customer@example.com explaining it.",
        ]
        states = [run_agent(goal, memory) for goal in goals]
        used_tools = {step["tool"] for state in states for step in state["steps"]}
        self.assertEqual(used_tools, {"query_sales", "calculate", "search_kb", "draft_email"})
        self.assertTrue(all(state["status"] == "completed" for state in states))
        self.assertTrue(
            all(state["messages"][-1]["content"].startswith("Final Answer:") for state in states)
        )


if __name__ == "__main__":
    unittest.main()
