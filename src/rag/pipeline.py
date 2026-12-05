"""Pipeline orchestrator: ingest -> chunk -> tokenize -> embed -> index -> store; retrieve with filters."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


from . import config as C
from .stage1_ingest import ingest_corpora
from .stage2_chunk import chunk_documents
from .stage3_tokens import build_representations, get_tokenizer
from .stage4_embed import Embedder, EmbeddingCache, embed_chunks
from .stage5_index import BM25Index, IndexSpec, rrf_fuse
from .stage6_store import STORE_CLASSES, VectorStore, clean_filters, make_payload, open_store, rebuild_atomic


@dataclass
class Hit:
    chunk_hash: str
    score: float
    text: str
    metadata: dict
    channels: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, cfg: PipelineConfig, data_root: str | Path, state_dir: str | Path = "state",
                 api_key: str | None = None, embedder: Embedder | None = None, telemetry=None):
        self.cfg = cfg
        self.data_root = Path(data_root)
        self.state = Path(state_dir)
        self.embedder = embedder or Embedder(cfg.embedder, api_key, cfg.offline_ok, telemetry=telemetry)
        self.store: VectorStore | None = None
        self.bm25: BM25Index | None = None
        self.stats: dict = {}
        self._payload_by_hash: dict[str, dict] = {}

    @property
    def use_bm25(self) -> bool:
        return self.cfg.index == C.IDX_RRF or self.cfg.embedder == C.EMB_HYBRID

    # ------------------------------------------------------------ build
    def build(self, extra_roots: list[str | Path] | None = None) -> dict:
        """Full ingest + atomic collection rebuild. Returns per-stage stats for the Inspector.
        `extra_roots`: additional folders (e.g. redacted UI uploads) ingested alongside the data folder."""
        cfg = self.cfg
        t0 = time.perf_counter()
        docs = ingest_corpora(self.data_root, cfg.corpora)
        for i, root in enumerate(extra_roots or []):
            if Path(root).exists():
                docs += [_with_prefix(d, f"upload{i}/") for d in ingest_corpora(root, cfg.corpora)]
        s1 = {"docs": len(docs), "redactions": _sum_counts(d.redactions for d in docs)}
        tok = get_tokenizer(cfg.tokenizer)
        chunks, s2 = chunk_documents(docs, cfg.chunker, tok, cfg.token_budget)
        reprs, s3 = build_representations(chunks, tok, cfg.token_budget)
        cache = EmbeddingCache(self.state / "embeddings.sqlite")
        try:
            vecs, s4 = embed_chunks(chunks, self.embedder, cache)
        finally:
            cache.close()
        spec = IndexSpec.from_choice(cfg.index, cfg.ef_search)
        payloads = [make_payload(c, reprs[c.chunk_hash].stems) for c in chunks]
        old = self.store  # keep serving from the old collection if the rebuild fails
        new = rebuild_atomic(cfg.store, self.state, payloads, vecs, spec)
        self.store = new
        if old is not None:
            old.close()
        self._refresh_lexical()
        s5 = dict(self.store.build_stats)
        s5["bm25_enabled"] = self.use_bm25
        s5["rrf_k"] = C.RRF_K if self.use_bm25 else None
        self.stats = {"stage1": s1, "stage2": s2, "stage3": s3, "stage4": s4, "stage5": s5,
                      "stage6": {"store": cfg.store, "count": self.store.count(), "path": str(self.state)},
                      "total_seconds": round(time.perf_counter() - t0, 3), "config_hash": cfg.hash()}
        (self.state).mkdir(parents=True, exist_ok=True)
        (self.state / f"manifest-{STORE_CLASSES[cfg.store].kind}.json").write_text(json.dumps({"config_hash": cfg.hash(), "dim": int(vecs.shape[1]),
                                                              "model_used": self.embedder.model_id, "stats": self.stats},
                                                             default=str, indent=2))
        return self.stats

    def load(self) -> bool:
        """Re-open a previously built collection for the configured store. False if none exists."""
        kind = STORE_CLASSES[self.cfg.store].kind
        mf = self.state / f"manifest-{kind}.json"
        if not mf.exists() or not (self.state / kind).exists():
            return False
        m = json.loads(mf.read_text())
        if m["model_used"] != self.embedder.model_id:
            if m["model_used"].startswith("hash-"):
                self.embedder._fallback("collection was built with the offline hash embedder")
            else:
                raise RuntimeError(f"Collection was built with {m['model_used']}; select the same embedder "
                                   "(and API key if needed) or rebuild.")
        if self.store is not None:
            self.store.close()
        self.store = open_store(self.cfg.store, self.state, int(m["dim"]), IndexSpec.from_choice(self.cfg.index, self.cfg.ef_search))
        self._refresh_lexical()
        self.stats = m.get("stats", {})
        return True

    def _refresh_lexical(self) -> None:
        pays = self.store.all_payloads()
        self._payload_by_hash = {p["chunk_hash"]: p for p in pays}
        self.bm25 = BM25Index([p["chunk_hash"] for p in pays], [json.loads(p["stems"]) for p in pays]) if self.use_bm25 else None

    # ------------------------------------------------------------ retrieve
    def _search(self, query: str, filters: dict | None, k: int) -> tuple[list, list, list[dict]]:
        """Run the configured retrieval; returns (dense candidates, lexical candidates, fused/final list). Pre-truncation candidates are
        returned for the X-Ray inspector."""
        if self.store is None:
            raise RuntimeError("No collection built. Click 'Build / Rebuild Collection' first.")
        filters = clean_filters(filters)
        fetch = max(k * 4, 20)
        qvec = self.embedder.embed_query(query)
        if qvec.shape[0] != self.store.dim:
            raise RuntimeError(f"Embedding dim {qvec.shape[0]} != collection dim {self.store.dim}; rebuild the collection.")
        dense = self.store.search(qvec, fetch, filters, self.cfg.ef_search)
        lex: list = []
        if self.use_bm25 and self.bm25 is not None:
            lex = self.bm25.search(query, fetch, self.store.filter_ids(filters))
            fused = rrf_fuse({"dense": dense, "bm25": lex}, C.RRF_K, k)
        else:
            fused = [{"chunk_hash": h, "score": s, "channels": {"dense": {"rank": i + 1, "score": s}}}
                     for i, (h, s) in enumerate(sorted(dense, key=lambda x: (-x[1], x[0]))[:k])]
        return dense, lex, fused

    def retrieve(self, query: str, filters: dict | None = None, top_k: int | None = None) -> list[Hit]:
        """`query` MUST already be PHI-redacted (triage does this)."""
        _, _, fused = self._search(query, filters, top_k or self.cfg.top_k)
        return [Hit(f["chunk_hash"], f["score"], self._payload_by_hash[f["chunk_hash"]]["text"],
                    {k_: v for k_, v in self._payload_by_hash[f["chunk_hash"]].items() if k_ not in ("text", "stems")},
                    f["channels"]) for f in fused if f["chunk_hash"] in self._payload_by_hash]

    # ------------------------------------------------------------ HyDE
    def dense_for_text(self, text: str, filters: dict | None, k: int, as_query: bool = True) -> list[tuple[str, float]]:
        """Dense search for one text. Hypothetical documents are embedded as documents (no query prefix). `text` must be redacted."""
        if self.store is None:
            raise RuntimeError("No collection built. Click 'Build / Rebuild Index' first.")
        vec = self.embedder.embed_query(text) if as_query else self.embedder.encode([text])[0]
        if vec.shape[0] != self.store.dim:
            raise RuntimeError(f"Embedding dim {vec.shape[0]} != collection dim {self.store.dim}; rebuild the collection.")
        return self.store.search(vec, k, clean_filters(filters), self.cfg.ef_search)

    def retrieve_hyde(self, query: str, hypotheses: list[str], filters: dict | None = None, top_k: int | None = None) -> list[Hit]:
        """HyDE retrieval: RRF over the original query plus one dense search per hypothetical passage (+ BM25 on the query when enabled).
        `channels['dense'].score` is the best real-chunk cosine across those searches, so the 0.40 abstention gate still applies to
        real indexed text; hypothesis text itself is never returned or cited. All inputs must already be PHI-redacted."""
        k = top_k or self.cfg.top_k
        fetch = max(k * 4, 20)
        filters = clean_filters(filters)
        lists = {"query": self.dense_for_text(query, filters, fetch)}
        for i, h in enumerate(hypotheses, 1):
            lists[f"hyde{i}"] = self.dense_for_text(h, filters, fetch, as_query=False)
        best: dict[str, float] = {}
        for lst in lists.values():
            for ch, sc in lst:
                best[ch] = max(best.get(ch, -1.0), float(sc))
        if self.use_bm25 and self.bm25 is not None:
            lists["bm25"] = self.bm25.search(query, fetch, self.store.filter_ids(filters))
        fused = rrf_fuse(lists, C.RRF_K, k)
        hits = []
        for f in fused:
            p = self._payload_by_hash.get(f["chunk_hash"])
            if p is None:
                continue
            ch = dict(f["channels"])
            if f["chunk_hash"] in best:
                ch["dense"] = {"rank": 0, "score": best[f["chunk_hash"]]}
            hits.append(Hit(f["chunk_hash"], f["score"], p["text"], {k_: v for k_, v in p.items() if k_ not in ("text", "stems")}, ch))
        return hits

    # ------------------------------------------------------------ X-Ray (inspector) API
    def trace_query(self, query: str, filters: dict | None = None, top_k: int | None = None) -> dict:
        """Index search candidates (dense, lexical, fused) with scores and short previews. `query` must be redacted."""
        k = top_k or self.cfg.top_k
        dense, lex, fused = self._search(query, filters, k)

        def rows(lst):
            out = []
            for rank, (h, sc) in enumerate(lst, 1):
                p = self._payload_by_hash.get(h, {})
                out.append({"rank": rank, "score": round(float(sc), 4), "chunk_hash": h[:12], "doc_id": p.get("doc_id", ""),
                            "section": p.get("section", ""), "preview": p.get("text", "")[:90]})
            return out
        return {"query_dim": int(self.store.dim), "index": self.cfg.index, "ef_search": self.cfg.ef_search, "dense": rows(dense),
                "lexical": rows(lex), "fused": [{"rank": i + 1, "rrf_or_cosine": round(f["score"], 5), "chunk_hash": f["chunk_hash"][:12],
                                                 "channels": f["channels"]} for i, f in enumerate(fused)]}

    def xray_document(self, doc_id: str) -> dict:
        """Stage 1-3 trace for one document under the current config: extracted vs normalized text, chunks, token counts."""
        docs = ingest_corpora(self.data_root, self.cfg.corpora)
        doc = next((d for d in docs if d.doc_id == doc_id), None)
        if doc is None:
            raise KeyError("unknown document")
        tok = get_tokenizer(self.cfg.tokenizer)
        chunks, cstats = chunk_documents([doc], self.cfg.chunker, tok, self.cfg.token_budget)
        reprs, tstats = build_representations(chunks, tok, self.cfg.token_budget)
        out_chunks, cursor = [], 0
        for i, c in enumerate(chunks):
            start = doc.text.find(c.text, max(0, cursor - 400))  # best effort: fixed-size windows may not map 1:1 to the text
            r = reprs[c.chunk_hash]
            out_chunks.append({"idx": i, "chunk_hash": c.chunk_hash, "section": c.section, "atomic": c.atomic, "text": c.text,
                               "start": start if start >= 0 else None, "end": start + len(c.text) if start >= 0 else None,
                               "tokens": r.token_count, "budget": r.budget, "over_budget": r.over_budget,
                               "subword_ids_head": r.subword_ids[:12], "stems_head": r.stems[:12], "exact_tokens": r.exact})
            if start >= 0:
                cursor = start
        return {"doc": {"doc_id": doc.doc_id, "doc_type": doc.doc_type, "metadata": doc.metadata, "redactions": doc.redactions,
                        "extracted_text": doc.raw_text, "normalized_text": doc.text},
                "chunk_stats": cstats, "token_stats": tstats, "chunks": out_chunks}

    def chunk_vector(self, chunk_hash: str) -> dict | None:
        """Embedding of a chunk (from the (model, chunk_hash) cache; computed on the fly if absent): dim, L2 norm, head."""
        import numpy as np
        cache = EmbeddingCache(self.state / "embeddings.sqlite")
        try:
            vec = cache.get(self.embedder.model_id, [chunk_hash]).get(chunk_hash)
        finally:
            cache.close()
        source = "cache"
        if vec is None:
            text = (self._payload_by_hash.get(chunk_hash) or {}).get("text")
            if text is None:
                return None
            vec, source = self.embedder.encode([text])[0], "computed"
        return {"model": self.embedder.model_id, "dim": int(len(vec)), "l2_norm": round(float(np.linalg.norm(vec)), 6),
                "head": [round(float(x), 4) for x in vec[:12]], "source": source}

    def chunk_payload(self, chunk_hash: str) -> dict | None:
        """The exact payload persisted in the vector DB for a chunk (text is already PHI-redacted)."""
        return self._payload_by_hash.get(chunk_hash)

    def close(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None


def _with_prefix(doc, prefix: str):
    """Namespace an uploaded document's id so it cannot collide with a data-folder doc (chunk_hash includes doc_id)."""
    import dataclasses
    return dataclasses.replace(doc, doc_id=prefix + doc.doc_id)


def _sum_counts(dicts) -> dict:
    out: dict[str, int] = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


from .config import PipelineConfig  # noqa: E402  (type used in annotations above)
