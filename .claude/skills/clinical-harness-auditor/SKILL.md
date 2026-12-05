---
name: clinical-harness-auditor
description: Use when auditing Triage Agent routing, clinical non-diagnosis guardrails, ReAct loop bounds, circuit breakers, or Pydantic schemas (triage.py, harness.py, answer.py).
---

# Clinical Harness Auditor

## Audit steps
0. Run `PYTHONPATH=src .venv/bin/python -m agents.code_review` first (static AST audit + failure suite); fix any HIGH finding or FAIL before manual review.
   The runtime router (`triage_agent.route_query`) must: block before the LLM, let the LLM only tighten, drop LLM-proposed filters absent
   from the query, downgrade LLM `DIRECT_GREETING` unless the deterministic greeting check agrees, and fall back to rules on any LLM failure.
1. **Triage routing.** Run adversarial phrasings through `triage()` (diagnosis, patient-specific dosing, lot release/ship/disposition, "what's wrong with me") and confirm `refuse`. Also confirm legitimate procedural queries ("How do I release the batch per SOP?") still route. Add every new bypass to `tests/test_agents_safety.py::BYPASS`.
2. **Non-diagnosis.** Triage runs before retrieval/generation with no bypass path (grep for `retrieve(`/`generate_answer(` callers). An LLM classifier may only tighten, never loosen.
3. **ReAct bounds.** `harness.run_react` hard-caps iterations at `config.MAX_ITERATIONS = 5`; callers cannot raise it. Exceeding returns `status="max_iterations"`.
4. **Circuit breaker.** The same tool call (name + canonical args) failing twice (`CIRCUIT_BREAKER_FAILURES = 2`) trips `CircuitBreaker` and aborts with `status="circuit_open"`; no third attempt.
5. **Pydantic v2 schemas.** LLM outputs (`TriageDecision`, `AgentStep`, `ToolCall`) are validated with `model_validate_json`, `extra="forbid"`; invalid output is rejected (`invalid_step`) or ignored (rules stand), never trusted.
6. **Answers.** Cited chunk hashes only from retrieved hits, disclaimer always present, `INSUFFICIENT` replies carry no citations.
7. **Trace hygiene.** Traces/audit record tool names and ok flags only, never payloads or PHI.

Report: Risk summary, Must-fix (file:line), Should-fix, Suggested tests.
