import json

import numpy as np
import pytest

from rag import config as C
from rag.fallbacks import hash_embed
from rag.pipeline import Pipeline
from rag.stage4_embed import Embedder, EmbeddingCache
from rag.stage5_index import BM25Index, IndexSpec, build_faiss, faiss_search, rrf_fuse
from rag.stage6_store import rebuild_atomic
from tests.conftest import OfflineEmbedder


def _pipe(corpus, state, store=C.STORE_FAISS, index=C.IDX_HNSW, emb=C.EMB_BGE):
    cfg = C.PipelineConfig(store=store, index=index, embedder=emb)
    return Pipeline(cfg, corpus, state, embedder=OfflineEmbedder(emb, None, True))


def test_hash_embeddings_unit_norm_and_deterministic():
    a = hash_embed(["dyspnea grade 2", "lot ZX20431"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, hash_embed(["dyspnea grade 2", "lot ZX20431"]))


def test_embedding_cache_prevents_recompute(corpus, state):
    p = _pipe(corpus, state)
    p.build()
    first = p.stats["stage4"]
    assert first["cache_misses"] > 0 and first["cache_hits"] == 0
    p2 = _pipe(corpus, state)
    p2.build()
    assert p2.stats["stage4"]["cache_misses"] == 0 and p2.stats["stage4"]["cache_hits"] == first["cache_misses"]
    p.close(); p2.close()


def test_openrouter_without_key_falls_back_and_never_calls_network():
    e = Embedder(C.EMB_OPENROUTER, None, True)
    assert e.is_fallback and "key" in e.fallback_reason
    with pytest.raises(RuntimeError):
        Embedder(C.EMB_OPENROUTER, None, False)


def test_openrouter_embeddings_use_bearer_and_batch():
    import httpx
    seen = {}

    def handler(req: httpx.Request):
        seen["auth"] = req.headers["authorization"]
        body = json.loads(req.content)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0, 0.0]} for i in range(len(body["input"]))]})
    e = Embedder(C.EMB_OPENROUTER, "test-key-value", True, http=httpx.Client(transport=httpx.MockTransport(handler)))
    v = e.encode(["a", "b"])
    assert v.shape == (2, 3) and seen["auth"] == "Bearer test-key-value" and e.api_calls == 1


def test_api_failure_degrades_without_leaking_key():
    import httpx
    e = Embedder(C.EMB_OPENROUTER, "secret-abc-123456", True,
                 http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401, json={}))))
    e.encode(["x"])
    assert e.is_fallback and "secret-abc" not in (e.fallback_reason or "")


def test_flat_vs_hnsw_agree_and_stats():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(300, 32)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    flat, fs = build_faiss(v, IndexSpec("flat"))
    hnsw, hs = build_faiss(v, IndexSpec("hnsw", ef_search=128))
    assert hs["M"] == 16 and hs["efConstruction"] == 200 and hs["memory_bytes"] > fs["memory_bytes"] * 0.9
    q = v[7]
    top_flat = [r for r, _ in faiss_search(flat, q, 5, None, None)]
    top_hnsw = [r for r, _ in faiss_search(hnsw, q, 5, None, 128)]
    assert top_flat[0] == 7 and len(set(top_flat) & set(top_hnsw)) >= 4


def test_faiss_filter_only_returns_allowed():
    v = hash_embed([f"doc {i}" for i in range(50)])
    idx, _ = build_faiss(v, IndexSpec("hnsw"))
    got = faiss_search(idx, v[3], 10, {1, 2, 3}, 64)
    assert {r for r, _ in got} <= {1, 2, 3}
    assert faiss_search(idx, v[3], 10, set(), 64) == []


def test_rrf_math_and_deterministic_ties():
    fused = rrf_fuse({"dense": [("a", .9), ("b", .8)], "bm25": [("b", 5.), ("c", 4.)]}, k=60, top=3)
    assert fused[0]["chunk_hash"] == "b"
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    tie = rrf_fuse({"x": [("z", 1.0)], "y": [("a", 1.0)]}, top=2)
    assert [t["chunk_hash"] for t in tie] == ["a", "z"]


def test_bm25_exact_lot_code_and_synonym():
    idx = BM25Index(["h1", "h2"], [["lot", "zx20431", "assay"], ["dyspnea", "grade"]])
    assert idx.search("lot ZX20431", 3)[0][0] == "h1"
    assert idx.search("shortness of breath", 3)[0][0] == "h2"


@pytest.mark.parametrize("store", C.STORES)
@pytest.mark.parametrize("index", C.INDEXES)
def test_all_store_index_combinations_with_filters(corpus, state, store, index):
    p = _pipe(corpus, state, store, index, C.EMB_HYBRID if index == C.IDX_RRF else C.EMB_BGE)
    p.build()
    hits = p.retrieve("endotoxin limit batch release")
    assert hits and any("Endotoxin" in h.text or "endotoxin" in h.text.lower() for h in hits)
    sop = p.retrieve("dose", {"doc_type": "sop"})
    assert sop and all(h.metadata["doc_type"] == "sop" for h in sop)
    lot = p.retrieve("assay result", {"batch_lot": "ZX20431"})
    assert lot and all(h.metadata["batch_lot"] == "ZX20431" for h in lot)
    area = p.retrieve("dose", {"therapeutic_area": "cardiology"})
    assert area and all(h.metadata["therapeutic_area"] == "cardiology" for h in area)
    assert p.retrieve("zzz", {"batch_lot": "NOPE999"}) == []
    p.close()


def test_persistence_roundtrip(corpus, state):
    p = _pipe(corpus, state)
    p.build(); before = [h.chunk_hash for h in p.retrieve("adverse event reporting timeline")]; p.close()
    p2 = _pipe(corpus, state)
    assert p2.load()
    assert [h.chunk_hash for h in p2.retrieve("adverse event reporting timeline")] == before
    p2.close()


def test_deterministic_rebuild(corpus, state, tmp_path):
    runs = []
    for s in (state, tmp_path / "other"):
        p = _pipe(corpus, s); p.build()
        runs.append([(h.chunk_hash, round(h.score, 6)) for h in p.retrieve("dyspnea dose interruption")])
        p.close()
    assert runs[0] == runs[1]


def test_atomic_rebuild_leaves_live_untouched_on_failure(corpus, state):
    p = _pipe(corpus, state); p.build()
    n = p.store.count(); p.close()
    bad = [{"chunk_hash": "x"}]  # missing keys -> upsert fails inside staging
    with pytest.raises((KeyError, TypeError)):
        rebuild_atomic(C.STORE_FAISS, state, bad, np.zeros((1, 384), np.float32), IndexSpec("flat"))
    p2 = _pipe(corpus, state)
    assert p2.load() and p2.store.count() == n
    assert not [d for d in state.iterdir() if ".staging" in d.name or ".old" in d.name]
    p2.close()


def test_cache_class_roundtrip(tmp_path):
    c = EmbeddingCache(tmp_path / "e.sqlite")
    c.put("m", {"h": np.ones(3, np.float32)})
    assert np.array_equal(c.get("m", ["h"])["h"], np.ones(3)) and c.get("other", ["h"]) == {}
    c.close()
