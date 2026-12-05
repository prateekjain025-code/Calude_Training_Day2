import json

import pytest

from tests.conftest import OfflineEmbedder
from rag import config as C
from rag.answer import INSUFFICIENT, generate_answer
from rag.hyde import HydeResult, generate_hypotheses, score_hypotheses
from rag.llm import LLMError
from rag.pipeline import Pipeline
from rag.uploads import save_redacted_uploads


class FakeLLM:
    model = "anthropic/claude-sonnet-5.5"

    def __init__(self, out):
        self.out, self.calls = out, 0

    def chat(self, system, user, max_tokens=700, temperature=0.0):
        self.calls += 1
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


HYPS = ["SOP: the endotoxin limit is stated in the batch release specification.",
        "Protocol: exclusion criteria are listed in the eligibility section.",
        "Log: deviation recorded for the batch with the lot number noted."]


@pytest.fixture
def pipe(corpus, state):
    cfg = C.PipelineConfig(embedder=C.EMB_HYBRID, index=C.IDX_RRF)
    p = Pipeline(cfg, corpus, state, embedder=OfflineEmbedder(cfg.embedder, None, True))
    p.build()
    yield p
    p.close()


def test_generates_three_validated_passages_even_with_code_fence():
    r = generate_hypotheses("endotoxin limit?", FakeLLM("```json\n" + json.dumps({"hypotheses": HYPS}) + "\n```"))
    assert not r.fallback and len(r.hypotheses) == 3 and r.model.startswith("anthropic/")


@pytest.mark.parametrize("out", ["not json", '{"hypotheses": []}', '{"x": 1}', LLMError("HTTP 500")])
def test_invalid_or_failed_llm_falls_back(out):
    assert generate_hypotheses("q", FakeLLM(out)).fallback


def test_no_llm_falls_back_without_call():
    assert generate_hypotheses("q", None).fallback


def test_phi_in_passages_is_redacted():
    r = generate_hypotheses("q", FakeLLM(json.dumps({"hypotheses": ["Contact " + "jane" + "@example.com for details"]})))
    assert "@example.com" not in r.hypotheses[0].text


def test_scores_are_measured_ranked_and_bounded(pipe):
    r = score_hypotheses(pipe, HydeResult(hypotheses=[{"text": t} for t in HYPS]), None, top=3)
    confs = [h.confidence for h in r.hypotheses]
    assert confs == sorted(confs, reverse=True) and all(0.0 <= c <= 1.0 for c in confs) and r.hypotheses[0].top_chunk


def test_retrieve_hyde_returns_real_chunks_only_and_never_hypothesis_text(pipe):
    hits = pipe.retrieve_hyde("endotoxin limit batch release", HYPS)
    assert hits and all(h.text not in HYPS for h in hits)
    ans = generate_answer("endotoxin limit batch release", hits, None)
    assert ans.mode in ("extractive", "insufficient")
    assert not any(t in ans.text for t in HYPS)


def test_abstains_on_unrelated_query_with_hyde(pipe):
    hits = pipe.retrieve_hyde("zzqx plorb wumble", ["qqq vvv xxx"], top_k=3)
    assert all(h.channels["dense"]["score"] < C.ABSTAIN_THRESHOLD for h in hits) or generate_answer("zzqx", hits).text.startswith(INSUFFICIENT)


def test_upload_stores_only_redacted_text_and_is_retrievable(pipe, tmp_path):
    raw = ("# SOP-ZZ-999 Cryo Vial Handling\n\nThe zebrafish cryo vial must be thawed at 37C for exactly 90 seconds. Contact "
           + "jane" + "@example.com" + ".\n").encode()
    out = save_redacted_uploads([("../evil/zz.md", raw), ("x.exe", b"nope")], tmp_path / "up")
    assert out["saved"] == ["zz.md"] and out["skipped"][0][0] == "x.exe"
    files = list((tmp_path / "up").glob("*.md"))
    assert len(files) == 1 and "@example.com" not in files[0].read_text()
    pipe.build(extra_roots=[tmp_path / "up"])
    hits = pipe.retrieve_hyde("zebrafish cryo vial thaw seconds", ["Thaw the zebrafish cryo vial at 37C for 90 seconds."])
    assert any("zebrafish" in h.text for h in hits)
