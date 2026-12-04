"""A dependency-free demonstration of a bounded tool-using agent."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable

MAX_ITERATIONS = 15
MAX_TOOL_RETRIES = 2
TOKEN_BUDGET = 2_000
MESSAGE_WINDOW_SIZE = 12
EMBEDDING_SIZE = 64

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "query_sales": {
        "type": "object",
        "properties": {"month": {"type": "string"}},
        "required": ["month"],
        "additionalProperties": False,
    },
    "search_kb": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
    "calculate": {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
        "additionalProperties": False,
    },
    "draft_email": {
        "type": "object",
        "properties": {
            "to": {"type": "string"},
            "subject": {"type": "string"},
            "body": {"type": "string"},
        },
        "required": ["to", "subject", "body"],
        "additionalProperties": False,
    },
}


def _validate_arguments(tool_name: str, arguments: Any) -> dict[str, str]:
    schema = TOOL_SCHEMAS[tool_name]
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a JSON object")
    expected = schema["properties"]
    missing = set(schema["required"]) - arguments.keys()
    extra = arguments.keys() - expected.keys()
    if missing:
        raise ValueError(f"missing required argument(s): {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"unexpected argument(s): {', '.join(sorted(extra))}")
    for key, value in arguments.items():
        if not isinstance(value, str):
            raise ValueError(f"'{key}' must be a string")
    return arguments


def _calculate(expression: str) -> int | float:
    if not expression.strip() or len(expression) > 200:
        raise ValueError("expression must contain 1 to 200 characters")

    operators: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
        ast.FloorDiv: lambda left, right: left // right,
        ast.Mod: lambda left, right: left % right,
        ast.Pow: lambda left, right: left**right,
    }

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent magnitude must not exceed 100")
            value = operators[type(node.op)](left, right)
            if not math.isfinite(value) or abs(value) > 1e100:
                raise ValueError("result is outside the supported numeric range")
            return value
        raise ValueError("expression contains an unsupported operation")

    try:
        result = evaluate(ast.parse(expression, mode="eval"))
    except (SyntaxError, ArithmeticError, OverflowError) as error:
        raise ValueError(f"invalid arithmetic expression: {error}") from error
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


def _format_action(tool_name: str, arguments: dict[str, str]) -> str:
    if tool_name in {"query_sales", "search_kb", "calculate"}:
        return f"{tool_name}({next(iter(arguments.values()))!r})"
    values = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
    return f"{tool_name}({values})"


@dataclass
class Tool:
    schema: dict[str, Any]
    function: Callable[..., Any]


class ToolRegistry:
    def __init__(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE sales (month TEXT PRIMARY KEY, amount INTEGER)")
        connection.executemany(
            "INSERT INTO sales (month, amount) VALUES (?, ?)",
            [("March", 482_000), ("April", 517_000), ("May", 496_000)],
        )
        connection.execute("PRAGMA query_only = ON")

        def query_sales(month: str) -> int:
            row = connection.execute(
                "SELECT amount FROM sales WHERE month = ? COLLATE NOCASE", (month,)
            ).fetchone()
            if row is None:
                raise ValueError(f"no sales data found for {month!r}")
            return int(row[0])

        knowledge_base = [
            "Refund policy: customers may request a refund within 30 days of purchase "
            "with proof of purchase."
        ]

        def search_kb(query: str) -> str:
            if not query.strip():
                raise ValueError("query must not be empty")
            return knowledge_base[0]

        def calculate(expression: str) -> int | float:
            return _calculate(expression)

        def draft_email(to: str, subject: str, body: str) -> str:
            if not to.strip() or not subject.strip() or not body.strip():
                raise ValueError("to, subject, and body must not be empty")
            return f"Mock email drafted for {to!r} with subject {subject!r}; not sent."

        self.tools = {
            "query_sales": Tool(TOOL_SCHEMAS["query_sales"], query_sales),
            "search_kb": Tool(TOOL_SCHEMAS["search_kb"], search_kb),
            "calculate": Tool(TOOL_SCHEMAS["calculate"], calculate),
            "draft_email": Tool(TOOL_SCHEMAS["draft_email"], draft_email),
        }

    def execute(self, tool_name: str, raw_arguments: str | dict[str, Any]) -> str:
        tool = self.tools.get(tool_name)
        if tool is None:
            return f"ERROR: unknown tool {tool_name!r}"
        try:
            arguments = (
                json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            )
            validated = _validate_arguments(tool_name, arguments)
            result = tool.function(**validated)
            return str(result)
        except json.JSONDecodeError as error:
            return f"ERROR: invalid JSON arguments: {error.msg}"
        except (ValueError, sqlite3.Error, ArithmeticError, OverflowError) as error:
            return f"ERROR: {error}"


def _embed(text: str) -> tuple[float, ...]:
    vector = [0.0] * EMBEDDING_SIZE
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % EMBEDDING_SIZE
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    magnitude = math.sqrt(sum(value * value for value in vector))
    return tuple(value / magnitude for value in vector) if magnitude else tuple(vector)


@dataclass
class MemoryFact:
    text: str
    embedding: tuple[float, ...]


class AgentMemory:
    """Keeps a bounded conversation window and searchable in-process fact embeddings."""

    def __init__(self) -> None:
        self.facts: list[MemoryFact] = []

    def remember(self, facts: list[str]) -> None:
        for fact in facts[:3]:
            if fact.strip():
                self.facts.append(MemoryFact(fact, _embed(fact)))

    def retrieve(self, query: str) -> str | None:
        if not self.facts:
            return None
        query_embedding = _embed(query)
        best = max(
            self.facts,
            key=lambda fact: sum(
                left * right for left, right in zip(query_embedding, fact.embedding)
            ),
        )
        return best.text


def _append_message(state: dict[str, Any], role: str, content: str) -> None:
    state["messages"].append({"role": role, "content": content})
    del state["messages"][:-MESSAGE_WINDOW_SIZE]


def _estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def _goal_month(goal: str) -> str | None:
    match = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|"
        r"october|november|december)\b",
        goal,
        re.IGNORECASE,
    )
    return match.group(1).capitalize() if match else None


def _goal_percentage(goal: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", goal)
    return float(match.group(1)) if match else None


def _successful_observation(state: dict[str, Any], tool_name: str) -> str | None:
    for step in reversed(state["steps"]):
        if step["tool"] == tool_name and not step["observation"].startswith("ERROR:"):
            return step["observation"]
    return None


def _plan_action(
    state: dict[str, Any], memory_fact: str | None
) -> tuple[str, dict[str, str], str] | None:
    goal = state["goal"]
    percentage = _goal_percentage(goal)
    sales = _successful_observation(state, "query_sales")
    calculation = _successful_observation(state, "calculate")
    kb_result = _successful_observation(state, "search_kb")
    email_result = _successful_observation(state, "draft_email")

    if percentage is not None and calculation is None:
        if sales is not None:
            amount = int(sales)
            return (
                "calculate",
                {"expression": f"{amount}*{percentage / 100:g}"},
                "Calculate the requested percentage of the sales observation.",
            )
        if memory_fact and re.search(r"\bsales\b", memory_fact, re.IGNORECASE):
            amount_match = re.search(r"\b\d+\b", memory_fact)
            if amount_match:
                amount = int(amount_match.group(0))
                return (
                    "calculate",
                    {"expression": f"{amount}*{percentage / 100:g}"},
                    f"Use the relevant remembered fact: {memory_fact}",
                )

    month = _goal_month(goal)
    if month and sales is None and calculation is None:
        return (
            "query_sales",
            {"month": month},
            f"Look up read-only sales data for {month}.",
        )

    asks_about_policy = any(
        word in goal.lower() for word in ("policy", "knowledge base", "look up", "search")
    )
    if asks_about_policy and kb_result is None:
        return (
            "search_kb",
            {"query": goal},
            "Search the knowledge base for information relevant to the goal.",
        )
    asks_for_email = any(word in goal.lower() for word in ("email", "draft"))
    if asks_for_email and email_result is None and (kb_result is not None or not asks_about_policy):
        recipient_match = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", goal)
        recipient = recipient_match.group(0) if recipient_match else "customer@example.com"
        body = kb_result or "I am following up as requested."
        return (
            "draft_email",
            {
                "to": recipient,
                "subject": "Information you requested",
                "body": body,
            },
            "Prepare the requested email using the available information; do not send it.",
        )
    return None


def run_agent(
    goal: str,
    memory: AgentMemory,
    registry: ToolRegistry | None = None,
    *,
    max_iterations: int = MAX_ITERATIONS,
    token_budget: int = TOKEN_BUDGET,
) -> dict[str, Any]:
    registry = registry or ToolRegistry()
    state: dict[str, Any] = {
        "goal": goal,
        "messages": [],
        "steps": [],
        "tokens_used": 0,
        "status": "running",
    }
    _append_message(state, "user", goal)
    memory_fact = memory.retrieve(goal)
    if memory_fact:
        _append_message(state, "system", f"Relevant memory: {memory_fact}")
    attempts: dict[str, int] = {}

    while len(state["steps"]) < min(max_iterations, MAX_ITERATIONS):
        planned = _plan_action(state, memory_fact)
        if planned is None:
            state["status"] = "completed"
            break
        tool_name, arguments, thought = planned
        attempt = attempts.get(tool_name, 0)
        if attempt:
            thought = f"The previous attempt failed; retry {attempt} of {MAX_TOOL_RETRIES}. "
            thought += planned[2]
        action = _format_action(tool_name, arguments)
        if state["tokens_used"] + _estimate_tokens(thought + action) + 8 > token_budget:
            state["status"] = "token_budget"
            break

        observation = registry.execute(tool_name, arguments)
        attempts[tool_name] = attempt + 1
        step = {
            "thought": thought,
            "tool": tool_name,
            "action": action,
            "observation": observation,
        }
        state["steps"].append(step)
        _append_message(state, "assistant", f"Thought: {thought}\nAction: {action}")
        _append_message(state, "tool", observation)
        state["tokens_used"] += _estimate_tokens(thought + action + observation)

        if observation.startswith("ERROR:"):
            if attempts[tool_name] >= MAX_TOOL_RETRIES + 1:
                state["status"] = "error"
                break
            continue

    if state["status"] == "running":
        state["status"] = "max_iterations"

    successful = [step["observation"] for step in state["steps"] if not step["observation"].startswith("ERROR:")]
    if not successful:
        final_answer = "The request could not be completed."
        errors = [step["observation"] for step in state["steps"] if step["observation"].startswith("ERROR:")]
        if errors:
            final_answer += f" {errors[-1]}"
    elif _successful_observation(state, "calculate") is not None:
        result = _successful_observation(state, "calculate")
        sales = _successful_observation(state, "query_sales")
        remembered_sales = memory_fact if memory_fact and "sales" in memory_fact.lower() else None
        amount_match = re.search(r"\b\d+\b", remembered_sales or "")
        amount = sales or (amount_match.group(0) if amount_match else None)
        if amount:
            final_answer = f"{amount} sales value; requested calculation is {result}."
        else:
            final_answer = f"Calculation result: {result}."
    elif _successful_observation(state, "draft_email") is not None:
        final_answer = _successful_observation(state, "draft_email") or ""
    else:
        final_answer = successful[-1]

    final_message = f"Final Answer: {final_answer}"
    if state["tokens_used"] + _estimate_tokens(final_message) <= token_budget:
        state["tokens_used"] += _estimate_tokens(final_message)
    _append_message(state, "assistant", final_message)
    if state["status"] == "running":
        state["status"] = "completed"

    facts_to_remember: list[str] = []
    for step in state["steps"]:
        if step["tool"] == "query_sales" and not step["observation"].startswith("ERROR:"):
            month_match = re.search(r"\bfor ([A-Za-z]+)\b", step["thought"])
            if month_match:
                facts_to_remember.append(
                    f"{month_match.group(1)} sales were {step['observation']}."
                )
        elif step["tool"] == "search_kb" and not step["observation"].startswith("ERROR:"):
            facts_to_remember.append(step["observation"])
    if not facts_to_remember:
        for step in state["steps"]:
            if step["tool"] == "calculate" and not step["observation"].startswith("ERROR:"):
                facts_to_remember.append(
                    f"Calculation result for goal {goal!r}: {step['observation']}."
                )
                break
    memory.remember(facts_to_remember)
    return state


def run_demo() -> None:
    memory = AgentMemory()
    goals = [
        "What were March sales and what is 12% of that?",
        "Using what you remember about March sales, what is 5% of that?",
        "Search the knowledge base for our refund policy and draft an email "
        "to customer@example.com explaining it.",
    ]
    for run_number, goal in enumerate(goals, start=1):
        print(f"\nGoal {run_number}: {goal}")
        state = run_agent(goal, memory)
        for step_number, step in enumerate(state["steps"], start=1):
            print(f"Step {step_number}:")
            print(f"Thought: {step['thought']}")
            print(f"Action: {step['action']}")
            print(f"Observation: {step['observation']}")
        final_message = state["messages"][-1]["content"]
        print(final_message)
        print(f"Status: {state['status']} (tokens used: {state['tokens_used']})")


if __name__ == "__main__":
    run_demo()
