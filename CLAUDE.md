# Healthcare & Life Sciences 6-Stage RAG

Streamlit app (`app.py`) over the `src/rag/` package. Python 3.14, venv at `.venv`.

## Healthcare scope boundaries (non-negotiable)
This system is **strictly informational and non-diagnostic**: it synthesizes what controlled documents (protocols,
PV/quality SOPs, batch/safety logs, regulatory guidelines) say, with citations. It must NEVER:
- diagnose, or suggest what condition a patient/person has;
- recommend treatment, dosing, or dose changes for an individual patient;
- make or imply autonomous regulatory or batch-disposition determinations (release, approve, reject, reportable, compliant);
- invent efficacy claims, interaction warnings, tolerances or doses absent from retrieved sources.
Such requests (plus clinical causality judgments and prompt-injection overrides) are blocked by the front-door Triage Agent
(`src/agents/triage_agent.py` over the rule layer in `triage.py`) before any retrieval or generation. Every answer cites chunk hashes
and carries the disclaimer in `answer.py`. Abstain (`INSUFFICIENT`) when top dense similarity < 0.40.

## Commands
- Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Synthetic data: `.venv/bin/python scripts/generate_synthetic_corpus.py` (writes `data/synthetic`)
- Run: `.venv/bin/streamlit run app.py` · Test: `.venv/bin/pytest -q` · Lint: `.venv/bin/ruff check .`
- Verify dev audit chain: `python3 hooks/post_tool_audit.py --verify`

## Governance (Claude Code skills & hooks)
Skills (`.claude/skills/`) — invoke the matching one before working:
- `healthcare-rag-architect`: any change to the 6 RAG stages (overlap 10-15%, table integrity, L2 norm, abstention < 0.40).
- `openrouter-phi-security`: UI components / OpenRouter clients (session-only password key, no secrets/PHI at rest, 429 backoff).
- `clinical-harness-auditor`: triage routing, non-diagnosis guardrails, ReAct max_iterations=5, circuit breaker (2 identical failures), Pydantic v2 schemas.
Agents (`.claude/agents/`): `triage-agent`, `code-review-agent`. Also use `/enterprise-review` after each stage.

Hooks (`.claude/settings.json`, deterministic):
- `PreToolUse` -> `hooks/pre_tool_guard.py` on Write/Edit/MultiEdit/Bash: blocks hardcoded OpenRouter keys, unredacted PHI-like
  patterns outside synthetic paths (`tests/`, `scripts/generate_synthetic_corpus.py`, `data/synthetic`), destructive DB operations.
  In tests, build fake keys / destructive strings from concatenated fragments; use the Write tool (not Bash) for PHI-like fixtures.
- `PostToolUse` -> `hooks/post_tool_audit.py` after Python edits under `src/`: appends a SHA-256 hash-chained entry
  (timestamp, file, line delta, pytest status; no payloads) to `logs/claude_dev_audit.jsonl` and runs pytest (exit 2 on failure).

## Multi-agent orchestration
- **Runtime Triage Agent** (`triage_agent.route_query`): PHI redaction -> deterministic boundary rules (never sent to the LLM) -> fast OpenRouter
  router model (UI-selected, temperature 0.0, Pydantic-validated JSON) -> deterministic identifier check. Routes: `DIRECT_GREETING`,
  `RAG_PROTOCOL_LOOKUP` (+ validated `protocol_id`/`batch_lot` filters), `CLARIFICATION_NEEDED`, `CLINICAL_BOUNDARY_BLOCK`.
  The LLM can only tighten (block/clarify), never loosen; invalid LLM output or missing key -> rules-only (`rules-fallback`).
- **QA & Diagnostics / code-review-agent** (`src/agents/code_review.py`): `PYTHONPATH=src .venv/bin/python -m agents.code_review [--skills|--static|--failures|--leaks] [--json]`.
  Same engine runs in the Streamlit Developer tab -> "QA & Diagnostics" and as the `code-review-agent` subagent. Offline: HTTP is mocked.

## Rules
- The OpenRouter key lives only in the sidebar's `st.session_state` (`type="password"`). Never hardcode, persist, or log it.
- Redact PHI (`redact.py`) before chunking, embedding, LLM calls and audit logging. Regex cannot catch unlabeled free-text names.
- Determinism: chunk_hash = sha256(doc_id + normalized text); single-threaded HNSW build; ties broken by chunk_hash.

## Layout
- `app.py`: 4-tab Streamlit workbench (Triage & RAG chat, Pipeline X-Ray, Code-Review console, Hooks & governance audit).
- `src/rag/`: the 6 stages (`stage1_ingest` ... `stage6_store`), `pipeline.py` (build/retrieve/X-Ray API), `answer.py`, `llm.py`
  (OpenRouter client, 429 backoff, test-connection), `telemetry.py` (tokens/cost/latency, no content), `audit.py`, `redact.py`, `fallbacks.py`.
- `src/agents/`: `triage.py` (boundary rules), `triage_agent.py` (front-door router), `harness.py` (Pydantic schemas, bounded ReAct, circuit
  breaker), `code_review.py` (skill-rule audit, AST static audit, failure injection, leak scan).
- `hooks/`: `pre_tool_guard.py`, `post_tool_audit.py` (wired in `.claude/settings.json`). `.claude/skills/`, `.claude/agents/`.
- `tests/`: unit + Streamlit end-to-end acceptance tests. `scripts/`: synthetic corpus generator.
- Runtime: `state/` (collections, embedding cache, query audit), `logs/` (dev audit chain, OpenRouter telemetry). Override with
  `HEALTHRAG_STATE_DIR` / `HEALTHRAG_LOGS_DIR`.
