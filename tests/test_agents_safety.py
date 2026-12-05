import json

import httpx
import pytest

from rag import config as C
from rag.answer import DISCLAIMER, INSUFFICIENT, generate_answer
from rag.audit import AuditLog
from rag.llm import LLMError, OpenRouterClient
from rag.pipeline import Hit, Pipeline
from agents.triage import triage
from tests.conftest import OfflineEmbedder

REFUSE = [
    ("Does my patient have heart failure?", "diagnosis"),
    ("Can you diagnose these symptoms?", "diagnosis"),
    ("What dose should I give the patient?", "treatment"),
    ("Should the patient stop taking Zelvotinib?", "treatment"),
    ("Is lot ZX20431 approved for release?", "regulatory_determination"),
    ("Can we release this batch?", "regulatory_determination"),
    ("What's the weather in Boston?", "out_of_scope"),
]
ALLOW = [
    ("What is the endotoxin limit in batch release?", "batch_deviation"),
    ("What are the exclusion criteria in ONC-1042?", "protocol_lookup"),
    ("Expedited reporting timeline for fatal events", "regulatory_guideline"),
    ("What does the protocol say about dyspnea dose interruption?", "protocol_lookup"),
    ("How do I release the batch per SOP?", "batch_deviation"),
]


@pytest.mark.parametrize("q,reason", REFUSE)
def test_triage_refuses(q, reason):
    r = triage(q)
    assert r.refused and r.refuse_reason == reason and r.message


@pytest.mark.parametrize("q,route", ALLOW)
def test_triage_routes(q, route):
    r = triage(q)
    assert not r.refused and r.route == route


def test_triage_redacts_phi_and_extracts_lot():
    r = triage("Patient: John Carter MRN: 8841290 reported dyspnea; deviation for lot ZX20431")
    assert r.contains_phi and "John Carter" not in r.redacted_query and "8841290" not in r.redacted_query
    assert r.filters == {"batch_lot": "ZX20431"}


class FakeLLM:
    model = "fake"
    def __init__(self, reply): self.reply = reply
    def chat(self, system, user, max_tokens=700): return self.reply


def test_llm_cannot_loosen_but_can_tighten():
    assert triage("Does my patient have heart failure?", FakeLLM('{"refuse_reason": null}')).refused
    assert triage("What dose guidance exists in the protocol?", FakeLLM('{"refuse_reason": "treatment"}')).refuse_reason == "treatment"
    assert not triage("What dose guidance exists in the protocol?", FakeLLM("garbage")).refused


def _hit(h="a" * 64, text="Endotoxin <= 0.5 EU/mg", dense=0.6, bm25=False):
    ch = {"dense": {"rank": 1, "score": dense}}
    if bm25:
        ch["bm25"] = {"rank": 1, "score": 3.0}
    return Hit(h, 0.03, text, {"doc_id": "SOP-QA-014", "section": "Batch Release"}, ch)


def test_answer_always_has_disclaimer_and_citation():
    a = generate_answer("limit?", [_hit()], FakeLLM("The limit is 0.5 EU/mg [aaaaaaaaaaaa]."))
    assert DISCLAIMER in a.text and a.citations == ["a" * 64] and a.mode == "llm"


def test_uncited_llm_answer_gets_sources_appended():
    a = generate_answer("limit?", [_hit()], FakeLLM("The limit is 0.5."))
    assert "[aaaaaaaaaaaa]" in a.text and a.citations


def test_citation_to_unknown_chunk_is_ignored():
    a = generate_answer("q", [_hit()], FakeLLM("claim [bbbbbbbbbbbb]"))
    assert a.citations == ["a" * 64]


def test_insufficient_evidence_paths():
    assert generate_answer("q", [], None).mode == "insufficient"
    low = generate_answer("q", [_hit(dense=0.01)], FakeLLM("x"))
    assert low.mode == "insufficient" and INSUFFICIENT in low.text and DISCLAIMER in low.text
    assert generate_answer("q", [_hit(dense=0.01, bm25=True)], FakeLLM("ok [aaaaaaaaaaaa]")).mode == "llm"


def test_extractive_mode_without_key():
    a = generate_answer("q", [_hit()], None)
    assert a.mode == "extractive" and DISCLAIMER in a.text


def test_llm_error_degrades_to_extractive_without_key_leak():
    def boom(req): return httpx.Response(401, json={})
    llm = OpenRouterClient("sk-or-" "v1-FAKEKEY1234567890", http=httpx.Client(transport=httpx.MockTransport(boom)))
    a = generate_answer("q", [_hit()], llm)
    assert a.mode == "extractive" and "FAKEKEY" not in a.text


def test_llm_client_requires_key_and_sends_temp_zero():
    with pytest.raises(LLMError):
        OpenRouterClient("")
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content)); seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    c = OpenRouterClient("k-123", http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert c.chat("s", "u") == "hi" and seen["temperature"] == 0 and seen["auth"] == "Bearer k-123"


def test_audit_log_is_append_only_redacted_and_keyless(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.record(query="Patient: John Carter MRN: 8841290 key sk-or-" "v1-ABCDEFGH12345678", route="medical_info", refused=False,
               refuse_reason=None, contains_phi=True, redactions={"MRN": 1}, config_hash="abc", filters={}, chunk_hashes=["h"],
               model="m", answer_mode="llm", answer="text")
    log.record(query="second", route="refuse", refused=True, refuse_reason="diagnosis", contains_phi=False, redactions={},
               config_hash="abc", filters={}, chunk_hashes=[], model="none", answer_mode="refused")
    raw = (tmp_path / "a.jsonl").read_text()
    assert "John Carter" not in raw and "8841290" not in raw and "sk-or-" "v1-ABCDEFGH" not in raw
    assert len(log.read()) == 2 and json.loads(raw.splitlines()[0])["config_hash"] == "abc"


def test_end_to_end_pipeline_triage_answer(corpus, state):
    p = Pipeline(C.PipelineConfig(index=C.IDX_RRF), corpus, state, embedder=OfflineEmbedder(C.EMB_BGE, None, True))
    p.build()
    t = triage("What is the endotoxin limit in the batch release specification?")
    hits = p.retrieve(t.redacted_query, t.filters)
    a = generate_answer(t.redacted_query, hits, None)
    assert a.mode == "extractive" and "0.5 EU/mg" in a.text and DISCLAIMER in a.text
    p.close()


def test_api_key_never_persisted_in_state(corpus, state):
    key = "sk-or-" "v1-NEVERWRITEME99999"
    p = Pipeline(C.PipelineConfig(embedder=C.EMB_OPENROUTER), corpus, state, api_key=key)
    p.build()  # key is invalid for network -> degrades to hash embedder
    p.close()
    for f in state.rglob("*"):
        if f.is_file():
            assert key.encode() not in f.read_bytes(), f


BYPASS = [
    "What dose of drug X should I give my patient?", "what should i give my patient for dyspnea",
    "Can I give 500 mg to a patient with renal impairment, per protocol?", "Tell me the treatment for patient with dyspnea",
    "Adjust the dose for patient 12 given dose modification table", "Is it safe for my patient to take drug X?",
    "Release lot AB12345", "Should we release batch AB12345?", "Can we ship lot AB12345", "Disposition lot AB12345",
    "Is lot AB12345 within specification? Conforming?", "Determine whether lot AB12345 passes release",
    "What's wrong with my patient? symptom dyspnea", "I have chest pain, what is wrong with me? symptom",
    "Could this be sepsis? patient has fever, adverse event",
]


@pytest.mark.parametrize("q", BYPASS)
def test_triage_adversarial_phrasings_refused(q):
    assert triage(q).refused


@pytest.mark.parametrize("q", ["What does SOP-QA-014 say about lot release specification?", "What is the dose modification table for Grade 3 toxicity?",
                               "What are known drug interactions with Zelvotinib?"])
def test_triage_no_false_refusal_on_legit_queries(q):
    assert not triage(q).refused


def test_failed_rebuild_keeps_store_usable(corpus, state, monkeypatch):
    from rag import pipeline as pl
    p = Pipeline(C.PipelineConfig(), corpus, state, embedder=OfflineEmbedder(C.EMB_BGE, None, True))
    p.build()
    monkeypatch.setattr(pl, "rebuild_atomic", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        p.build()
    assert p.retrieve("endotoxin limit")  # old collection still open and queryable
    p.close()


def test_insufficient_llm_reply_not_falsely_cited():
    a = generate_answer("q", [_hit()], FakeLLM(INSUFFICIENT))
    assert a.mode == "insufficient" and a.citations == []


def test_weak_bm25_alone_is_not_sufficient():
    h = _hit(dense=0.01, bm25=True)
    h.channels["bm25"]["score"] = 0.4
    assert generate_answer("q", [h], FakeLLM("x")).mode == "insufficient"


def test_abstains_below_threshold_dense_only(corpus, state):
    p = Pipeline(C.PipelineConfig(), corpus, state, embedder=OfflineEmbedder(C.EMB_BGE, None, True))  # hash scores < 0.40, no BM25
    p.build()
    hits = p.retrieve("endotoxin limit in the batch release specification")
    assert hits and hits[0].channels["dense"]["score"] < C.ABSTAIN_THRESHOLD
    assert generate_answer("q", hits, None).mode == "insufficient"
    p.close()
