"""Stage 5: indexing & fusion (Flat IP, HNSW, BM25 + RRF)."""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import faiss
import numpy as np

from . import config as C
from .stage3_tokens import lexical_tokens

faiss.omp_set_num_threads(1)  # single-threaded build => deterministic HNSW graph


@dataclass
class IndexSpec:
    kind: str  # "flat" | "hnsw"
    M: int = C.HNSW_M
    ef_construction: int = C.HNSW_EF_CONSTRUCTION
    ef_search: int = 64

    @staticmethod
    def from_choice(index_choice: str, ef_search: int = 64) -> "IndexSpec":
        return IndexSpec("flat" if index_choice == C.IDX_FLAT else "hnsw", ef_search=ef_search)


def build_faiss(vectors: np.ndarray, spec: IndexSpec):
    """Build a FAISS index over L2-normalized vectors (IP == cosine). Returns (index, stats)."""
    t0 = time.perf_counter()
    dim = vectors.shape[1]
    if spec.kind == "flat":
        idx = faiss.IndexFlatIP(dim)
    else:
        idx = faiss.IndexHNSWFlat(dim, spec.M, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = spec.ef_construction
        idx.hnsw.efSearch = spec.ef_search
    if len(vectors):
        idx.add(np.ascontiguousarray(vectors, dtype=np.float32))
    mem = len(faiss.serialize_index(idx))
    return idx, {"index": spec.kind, "build_seconds": round(time.perf_counter() - t0, 4), "memory_bytes": int(mem),
                 "M": spec.M if spec.kind == "hnsw" else None,
                 "efConstruction": spec.ef_construction if spec.kind == "hnsw" else None,
                 "efSearch": spec.ef_search if spec.kind == "hnsw" else None, "vectors": int(len(vectors))}


def faiss_search(idx, qvec: np.ndarray, k: int, allowed_rows: set[int] | None, ef_search: int | None):
    """Filtered k-NN using a FAISS IDSelector; returns [(row, score)]."""
    if idx.ntotal == 0:
        return []
    q = np.ascontiguousarray(qvec.reshape(1, -1), dtype=np.float32)
    k = min(k, idx.ntotal)
    params = None
    if allowed_rows is not None:
        if not allowed_rows:
            return []
        sel = faiss.IDSelectorBatch(np.asarray(sorted(allowed_rows), dtype=np.int64))
        if isinstance(idx, faiss.IndexHNSWFlat):
            params = faiss.SearchParametersHNSW(sel=sel, efSearch=int(ef_search or 64))
        else:
            params = faiss.SearchParameters(sel=sel)
    elif isinstance(idx, faiss.IndexHNSWFlat) and ef_search:
        idx.hnsw.efSearch = int(ef_search)
    D, I = idx.search(q, k, params=params) if params is not None else idx.search(q, k)
    return [(int(i), float(d)) for d, i in zip(D[0], I[0]) if i >= 0]


class BM25Index:
    """Lexical channel over Stage-3 stems (drug/lot codes preserved verbatim).

    Okapi BM25 with Lucene-style IDF (always positive, so a term present in half the corpus still scores).
    """

    def __init__(self, hashes: list[str], stems: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.hashes, self.k1, self.b = hashes, k1, b
        self.tf = [Counter(s) for s in stems]
        self.len = [len(s) for s in stems]
        self.avgdl = (sum(self.len) / len(self.len)) if self.len else 0.0
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(stems)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        q = [w for w in lexical_tokens(query) if w in self.idf]
        if not q:
            return []
        out = []
        for h, tf, dl in zip(self.hashes, self.tf, self.len):
            if allowed is not None and h not in allowed:
                continue
            sc = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    sc += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            if sc > 0:
                out.append((h, sc))
        return sorted(out, key=lambda x: (-x[1], x[0]))[:k]


def rrf_fuse(rank_lists: dict[str, list[tuple[str, float]]], k: int = C.RRF_K, top: int = 10) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum 1/(k + rank). Ties broken by chunk_hash for determinism."""
    fused: dict[str, dict] = {}
    for channel, lst in rank_lists.items():
        for rank, (h, s) in enumerate(lst, 1):
            e = fused.setdefault(h, {"chunk_hash": h, "score": 0.0, "channels": {}})
            e["score"] += 1.0 / (k + rank)
            e["channels"][channel] = {"rank": rank, "score": s}
    return sorted(fused.values(), key=lambda e: (-e["score"], e["chunk_hash"]))[:top]
