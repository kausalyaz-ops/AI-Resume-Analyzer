# Task 3: Human Approval, Audit, and Cost Controls

Run `python Week8\Task3\app.py demo` to print the approval, rejection, rate-limit, and runaway-loop examples.
Run `python Week8\Task3\app.py` to serve the dependency-free WSGI API on `http://127.0.0.1:8000`.
`POST /runs` accepts `user_id`, `goal`, and an optional `actions` list; use `"scenario": "runaway"` to exercise the loop cap.
Use `GET /pending-actions`, then `POST /pending-actions/{id}/approve` or `/reject` to resume a waiting run.
`GET /runs/{run_id}` returns the masked step audit; `GET /usage?user_id={user_id}` reports recent usage.
