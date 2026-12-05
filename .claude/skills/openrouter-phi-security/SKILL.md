---
name: openrouter-phi-security
description: Use when building Streamlit UI components or OpenRouter client wrappers (llm.py, stage4_embed.py, app.py). Verifies API-key isolation, zero secrets/PHI on disk/logs/git, and exponential backoff on HTTP 429.
---

# OpenRouter & PHI Security

## Checklist
1. **Key isolation.** The key comes only from `st.text_input(..., type="password", key=...)`, lives in `st.session_state` for that browser session, and is passed into clients per call. Never module globals, `st.cache_*`, env files, config files, `state/`, logs, audit records, exception messages or git.
2. **Zero secrets/PHI at rest.** Nothing under `state/`, `logs/`, `data/` (except synthetic), or git contains `sk-or-` keys or unredacted PHI. Errors surface type + HTTP status only, never request headers. `audit.py` scrubs keys and PHI defensively.
3. **PHI before egress.** `triage()` redacts the query before any embedding or chat call. Redact retrieved text only if it was ingested unredacted (it should not be).
4. **Exponential backoff on 429.** Retry 429/5xx with delays 1s, 2s, 4s (`2 ** attempt`), bounded retries, per-request timeout. Cover with a test that patches `time.sleep` and asserts the delay sequence.
5. **Graceful degradation.** Missing key -> extractive answers / offline embedder with a visible UI notice; never fabricate output.

## Verify
`grep -rIn "sk-or-" . --exclude-dir=.venv` must show only the guard hook and test fixtures built from concatenated fragments. Run `.venv/bin/pytest -q tests/test_agents_safety.py tests/test_embed_index_store.py`.
