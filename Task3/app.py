import asyncio
import json
import logging
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import tiktoken
from dotenv import load_dotenv
from openai import AsyncOpenAI

ENV_FILE = Path(__file__).resolve().with_name(".env")
load_dotenv(dotenv_path=ENV_FILE)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("task3.tools")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
SYSTEM_TOKEN_BUDGET = 500
HISTORY_TOKEN_BUDGET = 3000
OUTPUT_TOKEN_BUDGET = 1000
SUMMARY_TOKEN_BUDGET = 500
MAX_TOOL_ROUNDS = 5

_ENCODING = tiktoken.get_encoding("o200k_base")

SYSTEM_PROMPT = (
    "You are a helpful order-support assistant. Use the provided tools for "
    "order, customer, and discount information. Treat tool errors as recoverable."
)

ORDERS: dict[str, dict[str, Any]] = {
    "1001": {"status": "shipped", "customer_id": 1},
    "1002": {"status": "processing", "customer_id": 2},
    "1003": {"status": "delivered", "customer_id": 1},
}
CUSTOMERS: dict[int, dict[str, Any]] = {
    1: {"name": "Avery Chen", "tier": "gold"},
    2: {"name": "Jordan Patel", "tier": "standard"},
}


def _function_tool(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


TOOLS = [
    _function_tool(
        "get_order_status",
        "Look up the current status and customer ID for an order. Returns an error if the order does not exist.",
        {
            "order_id": {
                "type": "string",
                "description": "Numeric order identifier, for example 1001.",
                "pattern": "^[0-9]+$",
            }
        },
        ["order_id"],
    ),
    _function_tool(
        "get_customer",
        "Look up a customer's name and membership tier by numeric customer ID.",
        {
            "customer_id": {
                "type": "integer",
                "description": "Numeric customer identifier returned by get_order_status.",
                "minimum": 1,
            }
        },
        ["customer_id"],
    ),
    _function_tool(
        "calculate_discount",
        "Calculate the discount amount and final price for a non-negative purchase and a percentage from 0 to 100.",
        {
            "amount": {
                "type": "number",
                "description": "Purchase amount before discount, in currency units.",
                "minimum": 0,
            },
            "discount_percent": {
                "type": "number",
                "description": "Discount percentage in the inclusive range 0 to 100.",
                "minimum": 0,
                "maximum": 100,
            },
        },
        ["amount", "discount_percent"],
    ),
]


def get_order_status(order_id: str) -> dict[str, Any]:
    if not isinstance(order_id, str) or not order_id.isdigit():
        raise ValueError("order_id must be a numeric string")
    order = ORDERS.get(order_id)
    if order is None:
        raise LookupError(f"Order {order_id} not found")
    return {"order_id": order_id, **order}


def get_customer(customer_id: int) -> dict[str, Any]:
    if type(customer_id) is not int or customer_id < 1:
        raise ValueError("customer_id must be a positive integer")
    customer = CUSTOMERS.get(customer_id)
    if customer is None:
        raise LookupError(f"Customer {customer_id} not found")
    return {"customer_id": customer_id, **customer}


def calculate_discount(amount: float, discount_percent: float) -> dict[str, float]:
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError("amount must be a number")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("amount must be non-negative")
    if isinstance(discount_percent, bool) or not isinstance(
        discount_percent, (int, float)
    ):
        raise ValueError("discount_percent must be a number")
    if not math.isfinite(discount_percent) or not 0 <= discount_percent <= 100:
        raise ValueError("discount_percent must be between 0 and 100")
    discount = round(amount * discount_percent / 100, 2)
    return {"discount": discount, "final_price": round(amount - discount, 2)}


ToolHandler = Callable[..., dict[str, Any]]
TOOL_HANDLERS: dict[str, ToolHandler] = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
    "calculate_discount": calculate_discount,
}


def _dispatch_tool(name: str, raw_arguments: str) -> dict[str, Any]:
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        arguments = json.loads(raw_arguments)
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be a JSON object")
        return handler(**arguments)
    except (json.JSONDecodeError, TypeError, ValueError, LookupError) as exc:
        return {"error": str(exc)}


async def execute_tool_calls(tool_calls: Sequence[Any]) -> list[dict[str, str]]:
    async def execute_one(tool_call: Any) -> dict[str, str]:
        call_id = str(getattr(tool_call, "id", ""))
        function = getattr(tool_call, "function", None)
        name = getattr(function, "name", "") if function is not None else ""
        arguments = (
            getattr(function, "arguments", "") if function is not None else ""
        )
        result = await asyncio.to_thread(_dispatch_tool, name, arguments)
        return {
            "tool_call_id": call_id,
            "role": "tool",
            "content": json.dumps(result, separators=(",", ":")),
        }

    return await asyncio.gather(*(execute_one(call) for call in tool_calls))


def _serialize_assistant_message(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    serialized: dict[str, Any] = {"role": "assistant"}
    content = getattr(message, "content", None)
    if content is not None:
        serialized["content"] = content
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        serialized["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in tool_calls
        ]
    return serialized


async def run_tool_loop(
    client: AsyncOpenAI,
    messages: list[dict[str, Any]],
    *,
    max_rounds: int = MAX_TOOL_ROUNDS,
    max_output_tokens: int = OUTPUT_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Run tool-call rounds, executing each round concurrently and in call order."""
    if not 1 <= max_rounds <= MAX_TOOL_ROUNDS:
        raise ValueError(f"max_rounds must be between 1 and {MAX_TOOL_ROUNDS}")

    all_tool_results: list[dict[str, str]] = []
    for round_number in range(1, max_rounds + 1):
        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=max_output_tokens,
        )
        assistant_message = response.choices[0].message
        messages.append(_serialize_assistant_message(assistant_message))
        tool_calls = assistant_message.tool_calls or []
        if not tool_calls:
            return {
                "content": assistant_message.content or "",
                "rounds": round_number,
                "tool_results": all_tool_results,
            }

        print(f"Tool calls in one round: {len(tool_calls)}")
        round_results = await execute_tool_calls(tool_calls)
        messages.extend(round_results)
        all_tool_results.extend(round_results)

    return {
        "content": None,
        "rounds": max_rounds,
        "tool_results": all_tool_results,
        "error": f"Maximum tool rounds ({max_rounds}) reached.",
    }


def count_message_tokens(messages: Sequence[dict[str, Any]]) -> int:
    """Estimate chat tokens including message framing and serialized tool calls."""
    count = 0
    for message in messages:
        count += 4
        for key, value in message.items():
            serialized = value if isinstance(value, str) else json.dumps(value)
            count += len(_ENCODING.encode(serialized))
            if key == "name":
                count -= 1
    return count + 2


def _truncate_to_tokens(text: str, token_limit: int) -> str:
    tokens = _ENCODING.encode(text)
    if len(tokens) <= token_limit:
        return text
    return _ENCODING.decode(tokens[:token_limit])


class Conversation:
    def __init__(
        self,
        client: AsyncOpenAI,
        system_prompt: str = SYSTEM_PROMPT,
        *,
        history_token_budget: int = HISTORY_TOKEN_BUDGET,
        output_token_budget: int = OUTPUT_TOKEN_BUDGET,
        summarizer: Callable[[Sequence[dict[str, Any]]], Any] | None = None,
    ) -> None:
        if count_message_tokens([{"role": "system", "content": system_prompt}]) > SYSTEM_TOKEN_BUDGET:
            raise ValueError(f"System prompt exceeds {SYSTEM_TOKEN_BUDGET} tokens")
        if not 64 <= history_token_budget <= HISTORY_TOKEN_BUDGET:
            raise ValueError(
                f"history_token_budget must be between 64 and {HISTORY_TOKEN_BUDGET}"
            )
        if not 1 <= output_token_budget <= OUTPUT_TOKEN_BUDGET:
            raise ValueError(
                f"output_token_budget must be between 1 and {OUTPUT_TOKEN_BUDGET}"
            )
        self.client = client
        self.system_prompt = system_prompt
        self.history_token_budget = history_token_budget
        self.output_token_budget = output_token_budget
        self.summarizer = summarizer
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        self.last_compaction: tuple[int, int] | None = None

    def history_tokens(self) -> int:
        return count_message_tokens(self.messages[1:])

    async def _summarize(
        self, older_messages: Sequence[dict[str, Any]]
    ) -> str:
        if self.summarizer is not None:
            summary = await self.summarizer(older_messages)
        else:
            response = await self.client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Summarize prior conversation facts needed for future "
                            "answers. Preserve names, numbers, commitments, and "
                            "explicitly stated facts. Return only the summary."
                        ),
                    },
                    *older_messages,
                ],
                max_tokens=SUMMARY_TOKEN_BUDGET,
            )
            summary = response.choices[0].message.content or ""
        return _truncate_to_tokens(str(summary), SUMMARY_TOKEN_BUDGET)

    @staticmethod
    def _group_turns(
        messages: Sequence[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
        prior_summary: list[dict[str, Any]] = []
        turns: list[list[dict[str, Any]]] = []
        for message in messages:
            if message.get("role") == "user":
                turns.append([message])
            elif turns:
                turns[-1].append(message)
            else:
                prior_summary.append(message)
        return prior_summary, turns

    async def _compact_history(self) -> None:
        before = self.history_tokens()
        self.last_compaction = None
        if before <= self.history_token_budget:
            return

        prior_summary, turns = self._group_turns(self.messages[1:])
        if not turns:
            raise ValueError("Conversation history cannot be compacted without user turns")

        recent_turns: list[list[dict[str, Any]]] = []
        recent_count = 0
        summary_reserve = min(SUMMARY_TOKEN_BUDGET, self.history_token_budget // 2)
        recent_budget = self.history_token_budget - summary_reserve - 16
        for turn in reversed(turns):
            turn_count = count_message_tokens(turn)
            if recent_turns and (
                recent_count + turn_count > recent_budget
            ):
                break
            recent_turns.insert(0, turn)
            recent_count += turn_count

        older_turns = turns[: len(turns) - len(recent_turns)]
        if not older_turns:
            raise ValueError(
                "A single conversation turn exceeds the configured history budget"
            )
        older_messages = [*prior_summary]
        for turn in older_turns:
            older_messages.extend(turn)

        summary_text = await self._summarize(older_messages)
        summary_message = {
            "role": "assistant",
            "content": f"Summary of earlier conversation: {summary_text}",
        }
        if count_message_tokens([summary_message]) > SUMMARY_TOKEN_BUDGET + 20:
            summary_message["content"] = _truncate_to_tokens(
                summary_message["content"], SUMMARY_TOKEN_BUDGET
            )

        recent_messages = [message for turn in recent_turns for message in turn]
        compacted_history = [summary_message, *recent_messages]
        after = count_message_tokens(compacted_history)
        if after > self.history_token_budget:
            raise ValueError(
                "History remains over budget after summarization; shorten the latest turn"
            )
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            *compacted_history,
        ]
        self.last_compaction = (before, after)
        logger.info("Conversation history %d tokens -> %d after summarizing", before, after)

    async def send(self, user_message: str) -> str:
        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("user_message must be a non-empty string")
        self.messages.append({"role": "user", "content": user_message})
        await self._compact_history()
        result = await run_tool_loop(
            self.client,
            self.messages,
            max_rounds=MAX_TOOL_ROUNDS,
            max_output_tokens=self.output_token_budget,
        )
        if result["content"] is None:
            answer = str(result["error"])
            self.messages.append({"role": "assistant", "content": answer})
            return answer
        return str(result["content"])


async def prove_stateless(client: AsyncOpenAI) -> None:
    """Demonstrate independent SDK request payloads, with no retained history."""
    request_payloads = [
        [{"role": "user", "content": "Remember the phrase amber-orbit-42."}],
        [{"role": "user", "content": "What phrase did I ask you to remember?"}],
    ]
    for payload in request_payloads:
        await client.chat.completions.create(
            model=MODEL,
            messages=payload,
            max_tokens=OUTPUT_TOKEN_BUDGET,
        )
    print(
        "Stateless calls: request 1 and request 2 each sent only their current message."
    )


async def run_demo(client: AsyncOpenAI) -> None:
    await prove_stateless(client)
    conversation = Conversation(client)
    for turn in range(1, 16):
        if turn == 1:
            prompt = (
                "Remember this important early fact for later: project code is "
                "ORBIT-73. Reply briefly."
            )
        elif turn == 15:
            prompt = (
                "What project code did I tell you at the beginning? Reply with "
                "the code only."
            )
        else:
            prompt = (
                f"Turn {turn}: Explain one useful customer-support practice in "
                "two sentences and keep the early project code available. "
                + (
                    "Confirm the issue, explain the next step, and record the "
                    "resolution for the customer. "
                    * 40
                )
            )
        answer = await conversation.send(prompt)
        if turn == 15:
            print(f"Turn 15 answer: {answer}")
            if conversation.last_compaction:
                before, after = conversation.last_compaction
                print(
                    f"Turn 15: history {before} tokens -> {after} after summarising"
                )
            else:
                print(
                    f"Turn 15: history {conversation.history_tokens()} tokens; "
                    "no summarization was needed"
                )


async def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            f"OPENAI_API_KEY is missing. Set it in {ENV_FILE} or the environment."
        )
    async with AsyncOpenAI() as client:
        await run_demo(client)


if __name__ == "__main__":
    asyncio.run(main())
