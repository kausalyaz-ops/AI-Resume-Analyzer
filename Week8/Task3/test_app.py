import io
import json
import unittest

from app import ControlPlane, RateLimitError, ToolRegistry, WSGIApplication


class WSGITestClient:
    def __init__(self, app):
        self.app = app

    def request(self, method, path, body=None):
        encoded = json.dumps(body or {}).encode("utf-8")
        environ = {
            "REQUEST_METHOD": method,
            "PATH_INFO": path.split("?", 1)[0],
            "QUERY_STRING": path.partition("?")[2],
            "CONTENT_LENGTH": str(len(encoded)) if body is not None else "0",
            "CONTENT_TYPE": "application/json",
            "wsgi.input": io.BytesIO(encoded),
        }
        captured = {}

        def start_response(status, headers):
            captured["status"] = int(status.split()[0])
            captured["headers"] = headers

        response = b"".join(self.app(environ, start_response))
        return captured["status"], json.loads(response.decode("utf-8"))


def send_email_action(recipient="customer@example.com"):
    return {
        "tool": "draft_email",
        "arguments": {
            "to": recipient,
            "subject": "Update",
            "body": "Your update is ready.",
            "send": True,
        },
    }


class HumanApprovalAuditTests(unittest.TestCase):
    def setUp(self):
        self.control = ControlPlane()
        self.client = WSGITestClient(WSGIApplication(self.control))

    def test_approval_executes_and_audit_masks_pii(self):
        status, created = self.client.request(
            "POST",
            "/runs",
            {"user_id": "alice", "goal": "Send customer update", "actions": [send_email_action()]},
        )
        self.assertEqual(status, 202)
        self.assertEqual(created["status"], "waiting_approval")
        self.assertEqual(self.control.registry.sent_emails, [])

        status, pending = self.client.request("GET", "/pending-actions")
        self.assertEqual(status, 200)
        action_id = pending["pending_actions"][0]["pending_id"]
        self.assertNotIn("customer@example.com", pending["pending_actions"][0]["action_input"])

        status, approved = self.client.request(
            "POST", f"/pending-actions/{action_id}/approve", {}
        )
        self.assertEqual(status, 200)
        self.assertEqual(approved["status"], "executed")
        self.assertEqual(len(self.control.registry.sent_emails), 1)

        status, run = self.client.request("GET", f"/runs/{created['run_id']}")
        self.assertEqual(status, 200)
        self.assertEqual(run["status"], "completed")
        self.assertEqual([step["step"] for step in run["steps"]], [1, 2])
        self.assertTrue(
            all(
                "customer@example.com" not in step[field]
                for step in run["steps"]
                for field in ("thought", "action", "action_input", "observation")
            )
        )

    def test_rejection_resumes_agent_without_sending(self):
        _, created = self.client.request(
            "POST",
            "/runs",
            {"user_id": "alice", "goal": "Send customer update", "actions": [send_email_action()]},
        )
        action_id = self.control.pending_actions()[0]["pending_id"]
        status, rejected = self.client.request(
            "POST", f"/pending-actions/{action_id}/reject", {}
        )
        self.assertEqual(status, 200)
        self.assertIn("not sent", rejected["observation"])
        self.assertEqual(self.control.registry.sent_emails, [])
        self.assertEqual(self.control.get_run(created["run_id"])["status"], "rejected")

    def test_send_delete_tool_cannot_run_without_approval(self):
        run = self.control.start_run("alice", "Send email")
        result = self.control.execute_tool(
            run["run_id"],
            "alice",
            "draft_email",
            send_email_action()["arguments"],
        )
        self.assertEqual(result["status"], "pending")
        self.assertEqual(self.control.registry.sent_emails, [])
        self.assertEqual(self.control.pending_actions()[0]["status"], "pending")

        bypass = self.control.execute_tool(
            run["run_id"],
            "alice",
            "draft_email",
            send_email_action()["arguments"],
            pending_id=result["pending_id"],
        )
        self.assertEqual(bypass["status"], "blocked")
        self.assertEqual(self.control.registry.sent_emails, [])

    def test_update_crm_also_requires_approval(self):
        run = self.control.start_run("alice", "Update CRM")
        requested = self.control.execute_tool(
            run["run_id"],
            "alice",
            "update_crm",
            {"record_id": "42", "field": "status", "value": "active"},
        )
        self.assertEqual(requested["status"], "pending")
        self.assertEqual(self.control.registry.crm_records, {})
        result = self.control.decide_action(requested["pending_id"], "approve")
        self.assertEqual(result["status"], "executed")
        self.assertEqual(self.control.registry.crm_records["42"]["status"], "active")

    def test_runaway_loop_stops_at_15_steps(self):
        status, run = self.client.request(
            "POST",
            "/runs",
            {"user_id": "alice", "goal": "Continue forever", "scenario": "runaway"},
        )
        self.assertEqual(status, 202)
        self.assertEqual(len(run["steps"]), 15)
        self.assertEqual(run["status"], "max_iterations")
        self.assertEqual(run["steps"][-1]["step"], 15)

    def test_sixth_run_in_one_hour_returns_429(self):
        for _ in range(5):
            status, _ = self.client.request(
                "POST", "/runs", {"user_id": "alice", "goal": "No action"}
            )
            self.assertEqual(status, 202)
        status, response = self.client.request(
            "POST", "/runs", {"user_id": "alice", "goal": "Sixth run"}
        )
        self.assertEqual(status, 429)
        self.assertIn("maximum 5 runs", response["error"])
        status, usage = self.client.request("GET", "/usage?user_id=alice")
        self.assertEqual(status, 200)
        self.assertEqual(usage["runs_last_hour"], 5)

    def test_token_budget_stops_before_tool_execution(self):
        control = ControlPlane(max_tokens_per_run=1)
        run = control.start_run(
            "alice",
            "Read sales",
            [{"tool": "query_sales", "arguments": {"month": "March"}}],
        )
        self.assertEqual(run["status"], "token_budget")
        self.assertEqual(run["steps"], [])

    def test_write_runs_and_notifies_without_approval(self):
        result = self.control.execute_tool(
            None,
            None,
            "draft_email",
            {
                "to": "customer@example.com",
                "subject": "Draft",
                "body": "Not sent.",
                "send": False,
            },
        )
        self.assertEqual(result["risk"], "WRITE")
        self.assertIn("notification", result)
        self.assertEqual(self.control.registry.sent_emails, [])


if __name__ == "__main__":
    unittest.main()
