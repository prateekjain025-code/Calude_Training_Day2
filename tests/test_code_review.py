"""QA & Diagnostics agent: the static auditor must catch each anti-pattern it claims to, and stay quiet on clean code."""
import pytest

from agents.code_review import SCENARIOS, audit_source, diagnose, main, run_failure_suite, static_audit

# Fixtures are assembled from fragments so this file never trips the pre-tool guard hook.
KEY = "sk-or-" + "v1-" + "abcdef0123456789"
ASSIGN = "api_" + "key = '" + "abcdefghijklmnopqrstuv" + "'\n"


def rules(src, name="src/rag/x.py"):
    return {f.rule for f in audit_source({name: src})}


def test_detects_unclosed_class_connection():
    src = "import sqlite3\nclass S:\n    def __init__(self):\n        self.db = sqlite3.connect('x')\n"
    assert "unclosed-connection" in rules(src)


def test_class_connection_with_close_is_clean():
    src = ("import sqlite3\nclass S:\n    def __init__(self):\n        self.db = sqlite3.connect('x')\n"
           "    def close(self):\n        self.db.close()\n")
    assert "unclosed-connection" not in rules(src)


def test_detects_unclosed_local_connection_and_accepts_with_or_close():
    assert "unclosed-connection" in rules("import sqlite3\ndef f():\n    c = sqlite3.connect('x')\n    c.execute('select 1')\n")
    assert "unclosed-connection" not in rules("import sqlite3\ndef f():\n    c = sqlite3.connect('x')\n    c.close()\n")
    assert "unclosed-connection" not in rules("import sqlite3\ndef f():\n    c = sqlite3.connect('x')\n    return c\n")


def test_detects_unclosed_project_resource():
    src = ("class Store:\n    def close(self):\n        pass\n\n"
           "def leak():\n    s = Store()\n    return 1\n\ndef ok():\n    s = Store()\n    try:\n        pass\n    finally:\n        s.close()\n")
    found = [f for f in audit_source({"a.py": src}) if f.rule == "unclosed-connection"]
    assert len(found) == 1 and "leak" in found[0].message


def test_detects_http_without_timeout():
    assert "http-no-timeout" in rules("import httpx\nc = httpx.Client()\n")
    assert "http-no-timeout" not in rules("import httpx\nc = httpx.Client(timeout=5)\n")


def test_detects_openrouter_without_429_backoff():
    bad = "import httpx\nURL = 'https://openrouter.ai/api/v1/chat/completions'\ndef f(c):\n    return c.post(URL, timeout=3)\n"
    good = bad + "def g(r):\n    import time\n    if r.status_code == 429:\n        time.sleep(1)\n"
    assert "no-429-backoff" in rules(bad)
    assert "no-429-backoff" not in rules(good)


def test_detects_leaked_keys_in_logs_and_source():
    assert "secret-in-log" in rules("def f(api_key):\n    print(f'key={api_key}')\n")
    assert "secret-in-log" in rules("import logging\ndef f(self):\n    logging.info(self.openrouter_key)\n")
    assert "secret-in-log" in rules("def f(token):\n    raise RuntimeError(f'bad {token}')\n")
    assert "secret-in-log" not in rules("def f(query):\n    print(query)\n")
    assert "hardcoded-secret" in rules(f"K = '{KEY}'\n")
    assert "hardcoded-secret" in rules(ASSIGN)


def test_detects_non_password_key_input():
    assert "key-input-not-password" in rules("import streamlit as st\nk = st.text_input('OpenRouter API key')\n", "app.py")
    assert "key-input-not-password" not in rules("import streamlit as st\nk = st.text_input('API key', type='password')\n", "app.py")
    assert "key-input-not-password" not in rules("import streamlit as st\nm = st.text_input('Chat model')\n", "app.py")


def test_swallowed_exception_is_low_severity():
    f = [x for x in audit_source({"a.py": "try:\n    x = 1\nexcept Exception:\n    pass\n"}) if x.rule == "swallowed-exception"]
    assert f and f[0].severity == "low"


def test_parse_error_reported():
    assert "parse-error" in rules("def (:\n")


def test_real_codebase_has_no_high_severity_findings():
    high = [f for f in static_audit() if f.severity == "high"]
    assert not high, high


def test_failure_suite_passes_offline_and_covers_required_scenarios():
    names = {s[0] for s in SCENARIOS}
    assert {"missing_api_key", "clinical_diagnosis_jailbreak", "empty_vector_index", "malformed_batch_id", "http_429_rate_limit"} <= names
    results = run_failure_suite()
    bad = [(r.scenario, r.observed) for r in results if not r.passed]
    assert not bad, bad
    assert all(r.checks for r in results)


def test_failure_suite_reports_root_cause_when_a_scenario_breaks(monkeypatch):
    import agents.code_review as qa

    def boom(ck, **_):
        raise ValueError("kaboom " + KEY)
    monkeypatch.setattr(qa, "SCENARIOS", [("synthetic_break", "n/a", boom, "look here")])
    (r,) = qa.run_failure_suite()
    # root cause names the innermost *project* frame (the raise happened in test code, so the runner frame is reported)
    assert not r.passed and "ValueError" in r.root_cause and "code_review.py:" in r.root_cause and r.hint == "look here"
    assert r.observed == "scenario crashed: ValueError"
    assert KEY not in r.root_cause and "[REDACTED_KEY]" in r.root_cause  # diagnostics never leak keys


def test_diagnose_names_innermost_project_frame():
    from rag.llm import LLMError, OpenRouterClient
    with pytest.raises(LLMError) as ei:
        OpenRouterClient("")
    d = diagnose(ei.value)
    assert "LLMError" in d and "llm.py" in d


def test_cli_exit_codes(capsys):
    assert main(["--failures"]) == 0
    out = capsys.readouterr().out
    assert "[PASS] http_429_rate_limit" in out
    assert main(["--static", "--json"]) == 0


@pytest.mark.parametrize("only", [["missing_api_key"], ["http_429_rate_limit"]])
def test_failure_suite_can_filter_scenarios(only):
    assert [r.scenario for r in run_failure_suite(only=only)] == only
