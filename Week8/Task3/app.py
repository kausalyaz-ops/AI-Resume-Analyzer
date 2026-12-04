"""Human approval, audit, and cost controls for a small tool-using agent."""

from __future__ import annotations

import ast
import json
import math
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import parse_qs

MAX_ITERATIONS = 15
MAX_TOKENS_PER_RUN = 4_096
MAX_RUNS_PER_USER_PER_HOUR = 5
TOOL_RISKS = {
    "query_sales": "READ",
    "calculate": "READ",
    "draft_email": "WRITE or SEND_DELETE depending on send",
    "update_crm": "SEND_DELETE",
}

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)"
)
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


class APIError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class RateLimitError(APIError):
    def __init__(self):
        super().__init__(429, "run limit exceeded: maximum 5 runs per user per hour")


class ToolRegistry:
    """Tool implementations with argument-dependent risk classification."""

    def __init__(self) -> None:
        self.sent_emails: list[dict[str, str]] = []
        self.crm_records: dict[str, dict[str, str]] = {}
        self.notifications: list[str] = []
        self._tools: dict[str, Callable[[dict[str, Any]], str]] = {
            "query_sales": self._query_sales,
            "calculate": self._calculate,
            "draft_email": self._draft_email,
            "update_crm": self._update_crm,
        }

    def risk_for(self, tool_name: str, action_input: dict[str, Any]) -> str:
        if tool_name not in self._tools:
            raise APIError(400, f"unknown tool: {tool_name}")
        if tool_name in {"query_sales", "calculate"}:
            return TOOL_RISKS[tool_name]
        if tool_name == "draft_email":
            return "SEND_DELETE" if action_input.get("send") is True else "WRITE"
        return TOOL_RISKS[tool_name]

    def perform(self, tool_name: str, action_input: dict[str, Any]) -> str:
        tool = self._tools.get(tool_name)
        if tool is None:
            raise APIError(400, f"unknown tool: {tool_name}")
        return tool(action_input)

    @staticmethod
    def _query_sales(action_input: dict[str, Any]) -> str:
        month = action_input.get("month")
        sales = {"March": 482_000, "April": 517_000, "May": 496_000}
        if not isinstance(month, str) or month.capitalize() not in sales:
            raise APIError(400, "month must be March, April, or May")
        return str(sales[month.capitalize()])

    @staticmethod
    def _calculate(action_input: dict[str, Any]) -> str:
        expression = action_input.get("expression")
        if not isinstance(expression, str) or len(expression) > 200:
            raise APIError(400, "expression must be a string of at most 200 characters")
        operators: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
            ast.Add: lambda a, b: a + b,
            ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b,
            ast.Div: lambda a, b: a / b,
        }

        def evaluate(node: ast.AST) -> int | float:
            if isinstance(node, ast.Expression):
                return evaluate(node.body)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in operators:
                return operators[type(node.op)](evaluate(node.left), evaluate(node.right))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = evaluate(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            raise APIError(400, "unsupported arithmetic expression")

        try:
            value = evaluate(ast.parse(expression, mode="eval"))
            if not math.isfinite(value):
                raise APIError(400, "calculation result is not finite")
            return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
        except (SyntaxError, ArithmeticError, OverflowError) as error:
            raise APIError(400, "invalid arithmetic expression") from error

    def _draft_email(self, action_input: dict[str, Any]) -> str:
        recipient = self._required_string(action_input, "to")
        subject = self._required_string(action_input, "subject")
        body = self._required_string(action_input, "body")
        if action_input.get("send") is True:
            self.sent_emails.append({"to": recipient, "subject": subject, "body": body})
            return f"Email sent to {recipient}."
        return f"Email draft prepared for {recipient}; not sent."

    def _update_crm(self, action_input: dict[str, Any]) -> str:
        record_id = self._required_string(action_input, "record_id")
        field = self._required_string(action_input, "field")
        value = self._required_string(action_input, "value")
        self.crm_records.setdefault(record_id, {})[field] = value
        return f"CRM record {record_id} updated."

    @staticmethod
    def _required_string(action_input: dict[str, Any], key: str) -> str:
        value = action_input.get(key)
        if not isinstance(value, str) or not value.strip():
            raise APIError(400, f"{key} must be a non-empty string")
        return value


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _mask_pii(text: str) -> str:
    text = _EMAIL_RE.sub("[EMAIL REDACTED]", text)
    text = _CARD_RE.sub("[CARD REDACTED]", text)
    return _PHONE_RE.sub("[PHONE REDACTED]", text)


def _tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class ControlPlane:
    def __init__(
        self,
        database: str = ":memory:",
        *,
        max_tokens_per_run: int = MAX_TOKENS_PER_RUN,
        max_runs_per_hour: int = MAX_RUNS_PER_USER_PER_HOUR,
        max_iterations: int = MAX_ITERATIONS,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.max_tokens_per_run = max_tokens_per_run
        self.max_runs_per_hour = max_runs_per_hour
        self.max_iterations = min(max_iterations, MAX_ITERATIONS)
        self.registry = registry or ToolRegistry()
        self._lock = threading.RLock()
        self.db = sqlite3.connect(database, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        with self.db:
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    result TEXT
                );
                CREATE TABLE IF NOT EXISTS pending_actions (
                    pending_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    user_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    action_input TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_steps (
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    timestamp TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    thought TEXT NOT NULL,
                    action TEXT NOT NULL,
                    action_input TEXT NOT NULL,
                    observation TEXT NOT NULL,
                    tokens INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    PRIMARY KEY (run_id, step)
                );
                """
            )

    def start_run(
        self,
        user_id: str,
        goal: str,
        actions: list[dict[str, Any]] | None = None,
        *,
        runaway: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(user_id, str) or not user_id.strip():
            raise APIError(400, "user_id must be a non-empty string")
        if not isinstance(goal, str) or not goal.strip():
            raise APIError(400, "goal must be a non-empty string")
        with self._lock:
            now = _timestamp()
            cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(
                timespec="microseconds"
            )
            count = self.db.execute(
                "SELECT COUNT(*) FROM runs WHERE user_id = ? AND created_at >= ?",
                (user_id, cutoff),
            ).fetchone()[0]
            if count >= self.max_runs_per_hour:
                raise RateLimitError()
            run_id = uuid.uuid4().hex
            with self.db:
                self.db.execute(
                    "INSERT INTO runs (run_id, user_id, goal, status, tokens_used, created_at) "
                    "VALUES (?, ?, ?, 'running', 0, ?)",
                    (run_id, user_id, goal, now),
                )

        if runaway:
            actions = [{"tool": "calculate", "arguments": {"expression": "1+1"}}] * (
                self.max_iterations + 5
            )
        self._run_actions(run_id, actions or [])
        return self.get_run(run_id)

    def _run_actions(self, run_id: str, actions: list[dict[str, Any]]) -> None:
        if not isinstance(actions, list):
            self._set_run_status(run_id, "error", "actions must be a list")
            return
        for action in actions:
            run = self.db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run["status"] != "running":
                return
            current_step = self.db.execute(
                "SELECT COUNT(*) FROM agent_steps WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            if current_step >= self.max_iterations:
                self._set_run_status(run_id, "max_iterations", "Runaway loop stopped safely.")
                return
            if not isinstance(action, dict):
                self._set_run_status(run_id, "error", "each action must be an object")
                return
            tool_name = action.get("tool")
            action_input = action.get("arguments", {})
            if not isinstance(tool_name, str) or not isinstance(action_input, dict):
                self._set_run_status(run_id, "error", "action needs tool and arguments object")
                return
            thought = f"Execute the selected {tool_name} tool."
            action_text = tool_name
            input_text = _json_text(action_input)
            preflight_tokens = _tokens(thought + action_text + input_text) + _tokens(input_text) + 32
            if run["tokens_used"] + preflight_tokens > self.max_tokens_per_run:
                self._set_run_status(run_id, "token_budget", "Maximum tokens per run reached.")
                return

            try:
                outcome = self.execute_tool(
                    run_id, run["user_id"], tool_name, action_input
                )
            except APIError as error:
                outcome = {"status": "error", "observation": str(error)}
            observation = (
                f"PENDING approval_id={outcome['pending_id']}"
                if outcome["status"] == "pending"
                else outcome.get("observation", "")
            )
            step_tokens = _tokens(thought + action_text + input_text + observation)
            self._add_step(
                run_id,
                current_step + 1,
                thought,
                action_text,
                input_text,
                observation,
                step_tokens,
                outcome["status"],
            )
            self._add_tokens(run_id, step_tokens)
            if outcome["status"] == "pending":
                self._set_run_status(run_id, "waiting_approval", observation)
                return
            if outcome["status"] == "error":
                self._set_run_status(run_id, "error", observation)
                return
        run = self.db.execute("SELECT status FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if run and run["status"] == "running":
            self._set_run_status(run_id, "completed", "Plan completed.")

    def execute_tool(
        self,
        run_id: str | None,
        user_id: str | None,
        tool_name: str,
        action_input: dict[str, Any],
        *,
        pending_id: str | None = None,
    ) -> dict[str, Any]:
        """Gate all tool calls by risk; SEND_DELETE requires an approved pending row."""
        if not isinstance(action_input, dict):
            raise APIError(400, "action_input must be an object")
        risk = self.registry.risk_for(tool_name, action_input)
        if risk == "SEND_DELETE":
            if pending_id is None:
                if run_id is None or user_id is None:
                    return {
                        "status": "blocked",
                        "observation": "Approval required before this tool can run.",
                    }
                run = self.db.execute(
                    "SELECT 1 FROM runs WHERE run_id = ? AND user_id = ?",
                    (run_id, user_id),
                ).fetchone()
                if run is None:
                    raise APIError(404, "run not found for pending action")
                pending_id = uuid.uuid4().hex
                with self.db:
                    self.db.execute(
                        "INSERT INTO pending_actions "
                        "(pending_id, run_id, user_id, tool_name, action_input, status, created_at) "
                        "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                        (pending_id, run_id, user_id, tool_name, _json_text(action_input), _timestamp()),
                    )
                return {"status": "pending", "pending_id": pending_id}

            with self._lock:
                pending = self.db.execute(
                    "SELECT * FROM pending_actions WHERE pending_id = ?", (pending_id,)
                ).fetchone()
                if (
                    pending is None
                    or pending["status"] != "approved"
                    or pending["run_id"] != run_id
                    or pending["tool_name"] != tool_name
                    or pending["action_input"] != _json_text(action_input)
                ):
                    return {
                        "status": "blocked",
                        "observation": "Approval required before this tool can run.",
                    }
                with self.db:
                    self.db.execute(
                        "UPDATE pending_actions SET status = 'executing' "
                        "WHERE pending_id = ? AND status = 'approved'",
                        (pending_id,),
                    )
                try:
                    result = self.registry.perform(tool_name, action_input)
                except (APIError, TypeError, ValueError, ArithmeticError, OverflowError) as error:
                    with self.db:
                        self.db.execute(
                            "UPDATE pending_actions SET status = 'failed', result = ? "
                            "WHERE pending_id = ?",
                            (str(error), pending_id),
                        )
                    raise
                with self.db:
                    self.db.execute(
                        "UPDATE pending_actions SET status = 'executed', result = ? "
                        "WHERE pending_id = ?",
                        (result, pending_id),
                    )
                return {"status": "executed", "observation": result, "risk": risk}

        result = self.registry.perform(tool_name, action_input)
        if risk == "WRITE":
            self.registry.notifications.append(f"Action completed: {tool_name}.")
            return {
                "status": "executed",
                "observation": result,
                "notification": self.registry.notifications[-1],
                "risk": risk,
            }
        return {"status": "executed", "observation": result, "risk": risk}

    def pending_actions(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT pending_id, run_id, user_id, tool_name, action_input, status, result, created_at "
            "FROM pending_actions ORDER BY created_at"
        ).fetchall()
        actions = []
        for row in rows:
            action_input = json.loads(row["action_input"])
            actions.append(
                {
                    "pending_id": row["pending_id"],
                    "run_id": row["run_id"],
                    "user_id": row["user_id"],
                    "tool_name": row["tool_name"],
                    "action_input": _mask_pii(_json_text(action_input)),
                    "status": row["status"],
                    "result": _mask_pii(row["result"] or ""),
                    "created_at": row["created_at"],
                }
            )
        return actions

    def decide_action(self, pending_id: str, decision: str) -> dict[str, Any]:
        if decision not in {"approve", "reject"}:
            raise APIError(400, "decision must be approve or reject")
        with self._lock:
            pending = self.db.execute(
                "SELECT * FROM pending_actions WHERE pending_id = ?", (pending_id,)
            ).fetchone()
            if pending is None:
                raise APIError(404, "pending action not found")
            if pending["status"] != "pending":
                raise APIError(409, f"pending action is already {pending['status']}")
            action_input = json.loads(pending["action_input"])
            run = self.db.execute(
                "SELECT * FROM runs WHERE run_id = ?", (pending["run_id"],)
            ).fetchone()
            if decision == "reject":
                observation = "Rejected by user; action not sent or applied."
                with self.db:
                    self.db.execute(
                        "UPDATE pending_actions SET status = 'rejected', result = ? "
                        "WHERE pending_id = ? AND status = 'pending'",
                        (observation, pending_id),
                    )
                self._resume_step(
                    run, pending["tool_name"], action_input, observation, "rejected", charge_tokens=False
                )
                self._set_run_status(run["run_id"], "rejected", observation)
                return {"status": "rejected", "observation": observation}

            thought = "Resume the paused agent after explicit user approval."
            action_text = pending["tool_name"]
            input_text = _json_text(action_input)
            reserve = _tokens(thought + action_text + input_text) + _tokens(input_text) + 32
            if run["tokens_used"] + reserve > self.max_tokens_per_run:
                raise APIError(409, "not enough token budget to resume this approved action")
            with self.db:
                self.db.execute(
                    "UPDATE pending_actions SET status = 'approved' "
                    "WHERE pending_id = ? AND status = 'pending'",
                    (pending_id,),
                )
            outcome = self.execute_tool(
                pending["run_id"],
                pending["user_id"],
                pending["tool_name"],
                action_input,
                pending_id=pending_id,
            )
            if outcome["status"] != "executed":
                raise APIError(409, "approved action was not executed")
            self._resume_step(
                run,
                pending["tool_name"],
                action_input,
                outcome["observation"],
                "executed",
            )
            self._set_run_status(run["run_id"], "completed", outcome["observation"])
            return outcome

    def _resume_step(
        self,
        run: sqlite3.Row,
        tool_name: str,
        action_input: dict[str, Any],
        observation: str,
        status: str,
        *,
        charge_tokens: bool = True,
    ) -> None:
        step = self.db.execute(
            "SELECT COUNT(*) FROM agent_steps WHERE run_id = ?", (run["run_id"],)
        ).fetchone()[0] + 1
        thought = "Resume the paused agent after the approval decision."
        input_text = _json_text(action_input)
        tokens = _tokens(thought + tool_name + input_text + observation) if charge_tokens else 0
        self._add_step(
            run["run_id"], step, thought, tool_name, input_text, observation, tokens, status
        )
        self._add_tokens(run["run_id"], tokens)

    def _add_step(
        self,
        run_id: str,
        step: int,
        thought: str,
        action: str,
        action_input: str,
        observation: str,
        tokens: int,
        status: str,
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO agent_steps "
                "(run_id, timestamp, step, thought, action, action_input, observation, tokens, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    _timestamp(),
                    step,
                    _mask_pii(thought),
                    _mask_pii(action),
                    _mask_pii(action_input),
                    _mask_pii(observation),
                    tokens,
                    status,
                ),
            )

    def _add_tokens(self, run_id: str, amount: int) -> None:
        with self.db:
            self.db.execute(
                "UPDATE runs SET tokens_used = tokens_used + ? WHERE run_id = ?",
                (amount, run_id),
            )

    def _set_run_status(self, run_id: str, status: str, result: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE runs SET status = ?, result = ? WHERE run_id = ?",
                (status, _mask_pii(result), run_id),
            )

    def get_run(self, run_id: str) -> dict[str, Any]:
        run = self.db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if run is None:
            raise APIError(404, "run not found")
        steps = self.db.execute(
            "SELECT run_id, timestamp, step, thought, action, action_input, observation, tokens, status "
            "FROM agent_steps WHERE run_id = ? ORDER BY step",
            (run_id,),
        ).fetchall()
        return {
            "run_id": run["run_id"],
            "user_id": run["user_id"],
            "goal": _mask_pii(run["goal"]),
            "status": run["status"],
            "tokens_used": run["tokens_used"],
            "result": run["result"],
            "steps": [dict(row) for row in steps],
        }

    def usage(self, user_id: str | None = None) -> dict[str, Any]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(
            timespec="microseconds"
        )
        if user_id:
            rows = self.db.execute(
                "SELECT COUNT(*) AS run_count, COALESCE(SUM(tokens_used), 0) AS tokens_used "
                "FROM runs WHERE user_id = ? AND created_at >= ?",
                (user_id, cutoff),
            ).fetchone()
            return {
                "user_id": user_id,
                "runs_last_hour": rows["run_count"],
                "tokens_last_hour": rows["tokens_used"],
                "max_runs_per_hour": self.max_runs_per_hour,
                "max_tokens_per_run": self.max_tokens_per_run,
            }
        rows = self.db.execute(
            "SELECT COUNT(*) AS run_count, COALESCE(SUM(tokens_used), 0) AS tokens_used "
            "FROM runs WHERE created_at >= ?",
            (cutoff,),
        ).fetchone()
        return {
            "runs_last_hour": rows["run_count"],
            "tokens_last_hour": rows["tokens_used"],
            "max_runs_per_user_per_hour": self.max_runs_per_hour,
            "max_tokens_per_run": self.max_tokens_per_run,
        }


class WSGIApplication:
    def __init__(self, control_plane: ControlPlane | None = None) -> None:
        self.control_plane = control_plane or ControlPlane()

    def __call__(self, environ: dict[str, Any], start_response: Callable[..., Any]) -> list[bytes]:
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "/")
        try:
            if method == "POST" and path == "/runs":
                body = self._read_json(environ)
                run = self.control_plane.start_run(
                    body.get("user_id"),
                    body.get("goal"),
                    body.get("actions", []),
                    runaway=body.get("scenario") == "runaway",
                )
                return self._respond(start_response, 202, run)
            if method == "GET" and path == "/pending-actions":
                return self._respond(
                    start_response, 200, {"pending_actions": self.control_plane.pending_actions()}
                )
            match = re.fullmatch(r"/pending-actions/([^/]+)/(approve|reject)", path)
            if method == "POST" and match:
                self._read_json(environ, allow_empty=True)
                result = self.control_plane.decide_action(match.group(1), match.group(2))
                return self._respond(start_response, 200, result)
            match = re.fullmatch(r"/runs/([^/]+)", path)
            if method == "GET" and match:
                return self._respond(
                    start_response, 200, self.control_plane.get_run(match.group(1))
                )
            if method == "GET" and path == "/usage":
                query = parse_qs(environ.get("QUERY_STRING", ""))
                user_id = query.get("user_id", [None])[0]
                return self._respond(start_response, 200, self.control_plane.usage(user_id))
            raise APIError(404, "route not found")
        except APIError as error:
            return self._respond(start_response, error.status, {"error": str(error)})
        except (ValueError, json.JSONDecodeError):
            return self._respond(start_response, 400, {"error": "invalid JSON request"})

    @staticmethod
    def _read_json(environ: dict[str, Any], allow_empty: bool = False) -> dict[str, Any]:
        try:
            length = int(environ.get("CONTENT_LENGTH") or "0")
        except ValueError as error:
            raise APIError(400, "invalid Content-Length") from error
        if length > 65_536:
            raise APIError(413, "request body too large")
        raw = environ["wsgi.input"].read(length) if length else b""
        if not raw and allow_empty:
            return {}
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise APIError(400, "JSON request body must be an object")
        return value

    @staticmethod
    def _respond(
        start_response: Callable[..., Any], status: int, payload: dict[str, Any]
    ) -> list[bytes]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        phrases = {200: "OK", 202: "Accepted", 400: "Bad Request", 404: "Not Found",
                   409: "Conflict", 413: "Payload Too Large", 429: "Too Many Requests"}
        start_response(
            f"{status} {phrases.get(status, 'Error')}",
            [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(body)))],
        )
        return [body]


application = WSGIApplication()


def run_demo() -> None:
    control = ControlPlane()
    run = control.start_run(
        "demo-user",
        "Send this customer the requested update.",
        [
            {
                "tool": "draft_email",
                "arguments": {
                    "to": "customer@example.com",
                    "subject": "Requested update",
                    "body": "Your request is complete.",
                    "send": True,
                },
            }
        ],
    )
    pending = control.pending_actions()[0]
    print(f"Agent wants: send_email(...) -> PENDING")
    approved = control.decide_action(pending["pending_id"], "approve")
    print(f"Approve -> {approved['observation']}")

    rejected_run = control.start_run(
        "demo-user",
        "Send another update.",
        [
            {
                "tool": "draft_email",
                "arguments": {
                    "to": "customer@example.com",
                    "subject": "Another update",
                    "body": "This will be rejected.",
                    "send": True,
                },
            }
        ],
    )
    rejected_id = control.pending_actions()[-1]["pending_id"]
    rejected = control.decide_action(rejected_id, "reject")
    print(f"Reject -> {rejected['observation']}")

    rate_control = ControlPlane()
    for _ in range(5):
        rate_control.start_run("rate-demo", "No tool action.")
    try:
        rate_control.start_run("rate-demo", "Sixth run.")
    except RateLimitError:
        print("Run 6 in one hour -> 429")
    runaway = ControlPlane().start_run("loop-demo", "Continue forever.", runaway=True)
    print(f"Runaway loop stopped at step {len(runaway['steps'])}")


if __name__ == "__main__":
    from wsgiref.simple_server import make_server

    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        print("Serving Task3 API on http://127.0.0.1:8000")
        make_server("127.0.0.1", 8000, application).serve_forever()
