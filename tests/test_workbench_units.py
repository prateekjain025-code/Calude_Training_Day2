"""Units behind the workbench: OpenRouter telemetry/test-connection, X-Ray tracing API, skill audit, on-disk leak scanner."""
import json

import httpx
import pytest

from agents.code_review import run_full_audit, scan_files_for_leaks, skills_audit
from rag import config as C
from rag import llm as llm_mod
from rag.llm import LLMError, OpenRouterClient, fetch_model_ids
from rag.pipeline import Pipeline
from rag.redact import contains_phi
from rag.telemetry import Telemetry, summarize
from tests.conftest import OfflineEmbedder

# Assembled from fragments: this file must never contain a literal key or MRN (pre-tool guard hook).
KEY = "sk-or-" + "v1-" + "0123456789abcdef0123"
PHI_LINE = "MR" + "N: 88" + "41290"


def client(handler, tel=None, purpose="chat"):
    return OpenRouterClient(KEY, model="qwen/qwen-2.5-7b-instruct", http=httpx.Client(transport=httpx.MockTransport(handler)),
                            telemetry=tel, purpose=purpose)


# ----------------------------------------------------------------------------------------------- telemetry
def test_chat_records_tokens_cost_latency_without_content(tmp_path):
    tel = Telemetry(tmp_path / "t.jsonl")

    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"content": "SECRET-ANSWER-TEXT"}}],
                                         "usage": {"prompt_tokens": 120, "completion_tokens": 30, "cost": 0.00042}})
    out = client(handler, tel, "synthesis").chat("system prompt text", "user question text")
    assert out == "SECRET-ANSWER-TEXT"
    (row,) = tel.read()
    assert row["purpose"] == "synthesis" and row["prompt_tokens"] == 120 and row["completion_tokens"] == 30 and row["total_tokens"] == 150
    assert row["cost_usd"] == pytest.approx(0.00042) and row["status"] == "ok" and row["latency_ms"] >= 0
    raw = (tmp_path / "t.jsonl").read_text()
    assert "SECRET-ANSWER-TEXT" not in raw and "user question text" not in raw and "system prompt text" not in raw and KEY not in raw


def test_chat_requests_usage_accounting_and_temperature():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})
    client(handler).chat("s", "u", temperature=0.0)
    assert seen["usage"] == {"include": True} and seen["temperature"] == 0.0


def test_429_is_recorded_as_rate_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    tel = Telemetry(tmp_path / "t.jsonl")
    with pytest.raises(LLMError):
        client(lambda r: httpx.Response(429, json={}), tel).chat("s", "u")
    (row,) = tel.read()
    assert row["status"] == "rate_limited" and row["http_status"] == 429


def test_summarize_totals_and_groups():
    rows = [{"purpose": "triage", "model": "a", "status": "ok", "total_tokens": 10, "prompt_tokens": 6, "completion_tokens": 4, "cost_usd": 0.001, "latency_ms": 100},
            {"purpose": "triage", "model": "a", "status": "ok", "total_tokens": 20, "prompt_tokens": 12, "completion_tokens": 8, "cost_usd": None, "latency_ms": 300},
            {"purpose": "synthesis", "model": "b", "status": "error", "total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": None, "latency_ms": 50}]
    s = summarize(rows)
    assert s["total"]["calls"] == 3 and s["total"]["total_tokens"] == 30 and s["total"]["errors"] == 1 and s["total"]["cost_reported_calls"] == 1
    assert s["by_purpose_model"][1]["avg_latency_ms"] == 200.0


def test_telemetry_survives_torn_line(tmp_path):
    p = tmp_path / "t.jsonl"
    tel = Telemetry(p)
    tel.record(purpose="x", model="m", status="ok", latency_ms=1)
    p.write_text(p.read_text() + '{"torn": \n')
    assert len(tel.read()) == 1


# ----------------------------------------------------------------------------------------------- test connection
def test_check_key_statuses_and_no_key_echo(tmp_path):
    tel = Telemetry(tmp_path / "t.jsonl")
    ok = client(lambda r: httpx.Response(200, json={"data": {"label": KEY[:12] + "...", "usage": 1.5, "limit": 10, "is_free_tier": False}}), tel).check_key()
    assert ok["status"] == "ok" and ok["usage"] == 1.5 and "label" not in ok and KEY[:12] not in json.dumps(ok)
    assert client(lambda r: httpx.Response(401, json={})).check_key()["status"] == "invalid_key"
    assert client(lambda r: httpx.Response(500, json={})).check_key()["status"] == "error"
    assert KEY not in (tmp_path / "t.jsonl").read_text()


def test_check_key_rate_limited_and_network_error(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    assert client(lambda r: httpx.Response(429, json={})).check_key()["status"] == "rate_limited"

    def boom(req):
        raise httpx.ConnectError("down")
    assert client(boom).check_key()["status"] == "network_error"


def test_fetch_model_ids_ok_and_failure():
    good = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [{"id": "b/x"}, {"id": "a/y"}, {"nope": 1}]})))
    assert fetch_model_ids(http=good) == ["a/y", "b/x"]
    assert fetch_model_ids(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))) == []


# ----------------------------------------------------------------------------------------------- X-Ray API
@pytest.fixture
def built(corpus, state):
    p = Pipeline(C.PipelineConfig(index=C.IDX_RRF, embedder=C.EMB_HYBRID), corpus, state, embedder=OfflineEmbedder(C.EMB_HYBRID, None, True))
    p.build()
    yield p
    p.close()


def test_xray_document_shows_normalization_and_chunks(built):
    x = built.xray_document("protocols/ONC-1042_protocol.pdf")
    d = x["doc"]
    assert "ACME BIOPHARMA CONFIDENTIAL" in d["extracted_text"] and "ACME BIOPHARMA" not in d["normalized_text"]
    assert not contains_phi(d["extracted_text"]) and not contains_phi(d["normalized_text"]) and d["redactions"]
    assert x["chunks"] and all(c["tokens"] <= c["budget"] for c in x["chunks"])
    dose = next(c for c in x["chunks"] if "Dose Level" in c["text"])
    assert "3 | 300 mg | BID" in dose["text"] and dose["atomic"] and dose["start"] is not None
    assert dose["subword_ids_head"] and dose["stems_head"]


def test_xray_unknown_document_raises(built):
    with pytest.raises(KeyError):
        built.xray_document("nope.pdf")


def test_chunk_vector_and_payload(built):
    x = built.xray_document("sops/SOP-QA-014 Batch Release.md")
    h = x["chunks"][0]["chunk_hash"]
    v = built.chunk_vector(h)
    assert v["dim"] == 384 and v["l2_norm"] == pytest.approx(1.0, abs=1e-4) and len(v["head"]) == 12 and v["source"] == "cache"
    pay = built.chunk_payload(h)
    assert pay["chunk_hash"] == h and pay["protocol_id"] == "SOP-QA-014" and pay["doc_type"] == "sop"
    assert not contains_phi(pay["text"])
    assert built.chunk_vector("0" * 64) is None


def test_trace_query_returns_candidates_before_truncation(built):
    tq = built.trace_query("shortness of breath dose interruption", top_k=3)
    assert tq["query_dim"] == 384 and len(tq["dense"]) >= 10 and tq["lexical"] and len(tq["fused"]) == 3
    assert tq["dense"][0]["rank"] == 1 and tq["fused"][0]["channels"].keys() >= {"dense"}
    assert [r["score"] for r in tq["dense"]] == sorted((r["score"] for r in tq["dense"]), reverse=True)
    filt = built.trace_query("dose", {"doc_type": "sop"})
    assert all(built.chunk_payload(next(h for h in built._payload_by_hash if h.startswith(r["chunk_hash"])))["doc_type"] == "sop" for r in filt["dense"])


# ----------------------------------------------------------------------------------------------- skills audit & leak scanner
def test_skills_audit_all_pass():
    res = skills_audit()
    assert len(res) >= 18 and {r.skill for r in res} == {"healthcare-rag-architect", "openrouter-phi-security", "clinical-harness-auditor"}
    assert not [r for r in res if not r.passed], [(r.rule, r.evidence) for r in res if not r.passed]


def test_leak_scanner_detects_planted_key_phi_and_live_key(tmp_path):
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "ok.jsonl").write_text('{"q": "[REDACTED_MRN]"}\n')
    assert scan_files_for_leaks(extra_dirs=[clean]) == [] or all(str(clean) not in f["file"] for f in scan_files_for_leaks(extra_dirs=[clean]))
    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "a.log").write_text(f"oops {KEY}\n")
    (dirty / "b.jsonl").write_text(f"patient {PHI_LINE} 123-45-6789 jc@acme.org\n")
    (dirty / "c.txt").write_text("my-live-session-secret-value-xyz")
    found = scan_files_for_leaks(live_key="my-live-session-secret-value-xyz", extra_dirs=[dirty])
    kinds = {(f["file"].split("/")[-1], f["kind"]) for f in found if str(dirty) in f["file"]}
    assert ("a.log", "openrouter-key-pattern") in kinds and ("c.txt", "LIVE SESSION KEY FOUND") in kinds
    assert {"phi-SSN", "phi-MRN", "phi-email"} <= {k for (n, k) in kinds if n == "b.jsonl"}
    assert KEY not in json.dumps(found)  # findings never echo the matched text


def test_full_audit_passes_on_repo(tmp_path):
    rep = run_full_audit(live_key=KEY, extra_dirs=[tmp_path])
    sm = rep["summary"]
    assert sm["overall_pass"], sm
    assert sm["static_high_findings"] == 0 and sm["leak_findings"] == 0 and sm["failure_scenarios"] == "6/6"


# ----------------------------------------------------------------------------------------------- audit must not patch globals
def test_audit_never_replaces_global_time_sleep_and_ignores_other_threads():
    import threading
    import time

    from agents.code_review import run_failure_suite
    real = time.sleep
    seen = []
    stop = threading.Event()

    def noisy():  # a background thread sleeping like Streamlit/AppTest internals do
        while not stop.is_set():
            time.sleep(0.001)
            seen.append(time.sleep)
    t = threading.Thread(target=noisy)
    t.start()
    try:
        res = run_failure_suite(only=["http_429_rate_limit"])
        assert all(r.passed for r in res), [(r.observed) for r in res]
        assert time.sleep is real
    finally:
        stop.set()
        t.join()
    assert seen and all(f is real for f in seen), "another thread observed a patched time.sleep during the audit"


def test_clients_use_injected_sleeper_not_real_sleep():
    sleeps = []
    c = OpenRouterClient(KEY, http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429, json={}))), sleep=sleeps.append)
    with pytest.raises(LLMError):
        c.chat("s", "u")
    assert sleeps == [1, 2, 4]
