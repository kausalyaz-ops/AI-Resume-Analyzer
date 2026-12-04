# Task 2: Guardrails

Guardrails must be enforced in code because prompts are guidance, not access controls.
Input validation can stop injection and remove PII before it reaches a model.
Output validation can catch secrets or unsafe content introduced during generation.
Tool results are untrusted data and must not be allowed to override system instructions.
Logging blocked events makes failures observable and supports debugging and review.
