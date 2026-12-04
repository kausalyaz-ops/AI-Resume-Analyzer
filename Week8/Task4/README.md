# Task 4: Demo UI and Presentation

## Architecture

The page in `demo_ui.py` is a small, dependency-free WSGI browser UI. It reuses Task2 input validation and Task3's risk-gated control plane and JSON routes. A run renders its masked audit steps; pending SEND_DELETE actions expose Approve and Reject controls, and the UI refreshes the audit after either decision. The sales, email-approval, and runaway-loop modes are deterministic demo scenarios.

## Run

From the workspace root, start the UI with `python Week8\Task4\demo_ui.py` and open `http://127.0.0.1:8001`. Use `python -m unittest discover -s Week8\Task4 -v` to run the UI/API integration tests.

## Five-minute presentation

1. **0:00-0:45 — Explain the page.** Point out the goal box, mode selector, live steps, pending-action panel, and token estimate.
2. **0:45-1:45 — Successful goal.** Select the read-only sales goal and run it. Show March sales (`482000`), the 12% calculation (`57840`), and the completed audit steps.
3. **1:45-3:00 — Human approval.** Select the email mode and run it. Show the pending action, approve it, then show the resumed run and completed audit trail. Explain that rejecting the action leaves it unsent.
4. **3:00-3:45 — Blocked injection.** Click **Try blocked injection**. Show that validation blocks it before creating a run and that the event appears in the application log.
5. **3:45-5:00 — Audit and controls.** Review the masked run steps, risk gate, 4,096-token cap, five-runs-per-hour limit, and 15-step runaway-loop cap.

## Trainer questions

**What if the agent does something wrong?** This UI blocks known prompt injections before a run starts, and Task3's risk checks prevent unapproved sends or CRM updates. Every run is visible in the masked audit trail, and a reviewer can reject a pending action before it executes. Task2 also supplies an output checker for generated content; this demo has no external LLM configured. These controls limit impact but do not guarantee that every mistake is detected.

**How much does a run cost?** This demo reports estimated tokens used and enforces a 4,096-token budget per run. It has no model or billing provider configured, so it cannot give a dollar price. In deployment, token counts can be multiplied by the selected model's current input/output rates and any tool or infrastructure charges.
