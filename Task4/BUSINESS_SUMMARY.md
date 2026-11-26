# Business summary: Golden Dataset and RAGAS

This evaluation checks whether an employee leave-policy assistant gives answers
that stay grounded in the supplied policy. The 15-question benchmark includes
eight direct questions, four questions that require combining separate policy
passages, and three questions whose answers are not specified by the document.
That mix matters for business use: a helpful system must find the right policy
details, combine them accurately when needed, and avoid inventing rules where
the policy is silent.

The evaluation compares a baseline that retrieves one passage with a candidate
that retrieves three. This is a targeted retrieval improvement for questions
that require evidence from multiple passages. RAGAS measures faithfulness,
answer relevancy, context precision, and context recall. The three lowest
faithfulness results are classified as retrieval failures when required evidence
was missed, or generation failures when the evidence was available but the answer
was not supported.

**Results are pending an API-backed run.** After configuring `OPENAI_API_KEY`,
run the evaluator and use its generated before/after metrics and failure
analysis here. The success target is faithfulness above 0.85; the example scores
in the assignment are not measured results for this project. Even a score above
target is not a guarantee of correctness or a substitute for HR review: the
source is a short FAQ and leaves some policy details unspecified.
