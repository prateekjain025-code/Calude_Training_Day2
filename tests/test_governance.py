"""Governance invariants: hooks, overlap, ReAct bounds, circuit breaker, Pydantic schemas, 429 backoff."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from rag import config as C
from agents.harness import AgentStep, CircuitBreaker, TriageDecision, run_react
from rag.llm import LLMError, OpenRouterClient
from rag.stage1_ingest import Document
from rag.stage2_chunk import chunk_documents
from rag.stage3_tokens import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "hooks" / "pre_tool_guard.py"
AUDIT = ROOT / "hooks" / "post_tool_audit.py"

# Fixtures are assembled from fragments so this file itself never trips the guard hook.
FAKE_KEY = "sk-or-" + "v1-" + "a1b2c3d4e5f6a7b8c9d0"
DROP = "DROP " + "TABLE chunks;"
RM_STATE = "rm -rf " + "state"


def guard(tool, **inp):
    r = subprocess.run([sys.executable, str(GUARD)], input=json.dumps({"tool_name": tool, "tool_input": inp}),
                       capture_output=True, text=True)
    return r.returncode, r.stderr


# ---------------------------------------------------------------- PreToolUse guard
@pytest.mark.parametrize("tool,inp", [
    ("Write", {"file_path": "src/x.py", "content": f"KEY = '{FAKE_KEY}'"}),
    ("Write", {"file_path": "tests/t.py", "content": FAKE_KEY}),          # keys are never allowed, even in tests
    ("Edit", {"file_path": "app.py", "old_string": "a", "new_string": FAKE_KEY}),
    ("Bash", {"command": f"curl -H 'Authorization: Bearer {FAKE_KEY}' https://openrouter.ai"}),
    ("Write", {"file_path": "src/x.py", "content": "ssn = '123-45-6789'"}),
    ("Write", {"file_path": "src/x.py", "content": "MRN: 88412907"}),
    ("Bash", {"command": "echo 'patient SSN 123-45-6789' > notes.txt"}),
    ("Bash", {"command": f"sqlite3 state/faiss/meta.sqlite \"{DROP}\""}),
    ("Write", {"file_path": "src/x.py", "content": "db.execute('" + "TRUNCATE " + "TABLE chunks')"}),
    ("Write", {"file_path": "src/x.py", "content": "client.delete" + "_collection('healthrag')"}),
    ("Bash", {"command": RM_STATE}),
])
def test_guard_blocks(tool, inp):
    code, err = guard(tool, **inp)
    assert code == 2 and "BLOCKED" in err
    assert FAKE_KEY not in err and "123-45-6789" not in err  # never echoes the offending text


@pytest.mark.parametrize("tool,inp", [
    ("Write", {"file_path": "src/x.py", "content": "def f():\n    return 1\n"}),
    ("Write", {"file_path": "tests/t.py", "content": "ssn = '123-45-6789'"}),       # synthetic fixture path
    ("Write", {"file_path": "src/rag/redact.py", "content": "re.compile(r'\\d{3}-\\d{2}-\\d{4}')  # 123-45-6789"}),
    ("Bash", {"command": ".venv/bin/pytest -q"}),
    ("Bash", {"command": "ls -la src"}),
    ("Write", {"file_path": "src/x.py", "content": "contact safety@example.com"}),
])
def test_guard_allows(tool, inp):
    assert guard(tool, **inp)[0] == 0


def test_guard_tolerates_garbage_stdin():
    r = subprocess.run([sys.executable, str(GUARD)], input="not json", capture_output=True, text=True)
    assert r.returncode == 0


# ---------------------------------------------------------------- PostToolUse audit chain
@pytest.fixture
def audit_mod(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("post_tool_audit", AUDIT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "LOG", tmp_path / "logs" / "a.jsonl")
    monkeypatch.setattr(m, "COUNTS", tmp_path / "logs" / "c.json")
    return m


def test_audit_chain_links_and_verifies(audit_mod):
    e1 = audit_mod.append_entry("src/a.py", 10, "pass")
    e2 = audit_mod.append_entry("src/b.py", -2, "fail")
    assert e1["prev_hash"] == "0" * 64 and e2["prev_hash"] == e1["hash"]
    assert audit_mod.verify() == (True, "ok")
    assert set(e1) == {"ts", "file", "line_delta", "pytest", "prev_hash", "hash"}  # no payloads/contents


def test_audit_detects_tampering(audit_mod):
    for i in range(3):
        audit_mod.append_entry(f"src/f{i}.py", i, "pass")
    lines = audit_mod.LOG.read_text().splitlines()
    rec = json.loads(lines[1])
    rec["line_delta"] = 999
    lines[1] = json.dumps(rec, sort_keys=True)
    audit_mod.LOG.write_text("\n".join(lines) + "\n")
    ok, msg = audit_mod.verify()
    assert not ok and "line 2" in msg


def test_line_delta_tracks_changes(audit_mod, tmp_path):
    f = tmp_path / "m.py"
    f.write_text("a\nb\nc\n")
    assert audit_mod.line_delta(f, "src/m.py") == 3
    f.write_text("a\nb\n")
    assert audit_mod.line_delta(f, "src/m.py") == -1


def test_post_hook_ignores_non_src_python(tmp_path):
    r = subprocess.run([sys.executable, str(AUDIT)], input=json.dumps({"tool_input": {"file_path": "tests/x.py"}}),
                       capture_output=True, text=True, env={"CLAUDE_PROJECT_DIR": str(tmp_path), "PATH": "/usr/bin"})
    assert r.returncode == 0 and not (tmp_path / "logs").exists()


def test_settings_wire_both_hooks_and_skills_exist():
    s = json.loads((ROOT / ".claude" / "settings.json").read_text())
    pre, post = s["hooks"]["PreToolUse"][0], s["hooks"]["PostToolUse"][0]
    assert {"Write", "Edit", "Bash"} <= set(pre["matcher"].split("|")) and "pre_tool_guard.py" in pre["hooks"][0]["command"]
    assert "post_tool_audit.py" in post["hooks"][0]["command"]
    for skill in ("healthcare-rag-architect", "openrouter-phi-security", "clinical-harness-auditor"):
        assert (ROOT / ".claude" / "skills" / skill / "SKILL.md").exists()


# ---------------------------------------------------------------- chunk overlap invariant
def test_overlap_ratio_enforced():
    assert 0.10 <= C.CHUNK_OVERLAP / C.CHUNK_TOKENS <= 0.15
    C.check_overlap(512, 64)
    for bad in (30, 90):
        with pytest.raises(ValueError):
            C.check_overlap(512, bad)
    tok = get_tokenizer(C.TOK_CL100K)
    d = Document("a.md", "text " * 50, "sop", "a.md", {})
    with pytest.raises(ValueError):
        chunk_documents([d], C.CHUNK_FIXED, tok, 512, 200)
    chunk_documents([d], C.CHUNK_FIXED, tok, 128)  # derived overlap stays within 10%-15%
    assert 0.10 <= C.overlap_for(128) / 128 <= 0.15


# ---------------------------------------------------------------- ReAct bounds & circuit breaker
def _call(tool, **args):
    return AgentStep(thought="t", action={"tool": tool, "args": args})


def test_react_hard_cap_of_five_iterations():
    calls = []

    def step(history):
        calls.append(1)
        return _call("ok", n=len(calls))
    res = run_react(step, {"ok": lambda n: n}, max_iterations=50)
    assert res.status == "max_iterations" and res.iterations == C.MAX_ITERATIONS == 5 and len(calls) == 5


def test_react_final_answer():
    steps = iter([_call("ok"), AgentStep(final="done")])
    res = run_react(lambda h: next(steps), {"ok": lambda: 1})
    assert res.status == "final" and res.final == "done" and res.iterations == 2


def test_circuit_breaker_trips_after_two_identical_failures():
    attempts = []

    def boom(q):
        attempts.append(q)
        raise TimeoutError("down")
    res = run_react(lambda h: _call("search", q="x"), {"search": boom})
    assert res.status == "circuit_open" and len(attempts) == C.CIRCUIT_BREAKER_FAILURES == 2
    assert all("down" not in json.dumps(t) for t in res.trace)  # trace has no payloads


def test_breaker_distinguishes_different_args():
    b = CircuitBreaker()
    b.record_failure("t", {"q": "a"})
    assert not b.tripped("t", {"q": "a"}) and not b.tripped("t", {"q": "b"})
    b.record_failure("t", {"q": "a"})
    assert b.tripped("t", {"q": "a"}) and not b.tripped("t", {"q": "b"})
    b.record_failure("t", {"q": "b"})
    assert not b.tripped("t", {"q": "b"})


def test_unknown_tool_counts_as_failure_and_invalid_step_stops():
    assert run_react(lambda h: _call("nope"), {}).status == "circuit_open"
    assert run_react(lambda h: {"thought": "x"}, {}).status == "invalid_step"
    assert run_react(lambda h: "not json", {}).status == "invalid_step"


# ---------------------------------------------------------------- Pydantic v2 schemas
def test_pydantic_schemas_strict():
    assert TriageDecision.model_validate_json('{"refuse_reason": "diagnosis"}').refuse_reason == "diagnosis"
    for bad in ('{"refuse_reason": "banana"}', '{"refuse_reason": null, "extra": 1}'):
        with pytest.raises(ValidationError):
            TriageDecision.model_validate_json(bad)
    with pytest.raises(ValidationError):
        AgentStep(thought="both", final="x", action={"tool": "t"})
    with pytest.raises(ValidationError):
        AgentStep(thought="neither")


# ---------------------------------------------------------------- 429 exponential backoff
def _client(statuses, sleeps, monkeypatch):
    monkeypatch.setattr("rag.llm.time.sleep", lambda s: sleeps.append(s))
    it = iter(statuses)

    def handler(req):
        return httpx.Response(next(it), json={"choices": [{"message": {"content": "ok"}}]})
    return OpenRouterClient("k-test-123", http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_429_backs_off_exponentially_then_succeeds(monkeypatch):
    sleeps = []
    assert _client([429, 429, 200], sleeps, monkeypatch).chat("s", "u") == "ok"
    assert sleeps == [1, 2]


def test_429_exhausts_retries_with_sanitized_error(monkeypatch):
    sleeps = []
    with pytest.raises(LLMError) as e:
        _client([429, 429, 429], sleeps, monkeypatch).chat("s", "u")
    assert sleeps == [1, 2, 4] and "k-test-123" not in str(e.value)
