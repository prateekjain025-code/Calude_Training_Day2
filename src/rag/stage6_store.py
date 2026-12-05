"""Stage 6: vector DB & persistence. FAISS+SQLite, ChromaDB, Qdrant behind one interface.

Metadata filters: therapeutic_area, doc_type, batch_lot. Atomic rebuild via staging dir + rename swap.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from . import config as C
from .stage5_index import IndexSpec, build_faiss, faiss_search

FILTER_KEYS = ("therapeutic_area", "doc_type", "batch_lot", "protocol_id")
PAYLOAD_KEYS = ("chunk_hash", "text", "doc_id", "section", "doc_type", "therapeutic_area", "batch_lot",
                "protocol_id", "effective_date", "source", "stems")


def clean_filters(filters: dict | None) -> dict:
    return {k: v for k, v in (filters or {}).items() if k in FILTER_KEYS and v}


def make_payload(chunk, stems: list[str]) -> dict:
    m = chunk.metadata
    return {"chunk_hash": chunk.chunk_hash, "text": chunk.text, "doc_id": chunk.doc_id, "section": chunk.section,
            "doc_type": m.get("doc_type", ""), "therapeutic_area": m.get("therapeutic_area", ""),
            "batch_lot": m.get("batch_lot", ""), "protocol_id": m.get("protocol_id", ""),
            "effective_date": m.get("effective_date", ""), "source": m.get("source", ""),
            "stems": json.dumps(stems)}


class VectorStore(ABC):
    kind: str

    def __init__(self, path: Path, dim: int, spec: IndexSpec):
        self.path, self.dim, self.spec = Path(path), dim, spec
        self.build_stats: dict = {}

    @abstractmethod
    def upsert(self, payloads: list[dict], vectors: np.ndarray) -> None: ...
    @abstractmethod
    def finalize(self) -> None: ...  # build/persist index
    @abstractmethod
    def search(self, qvec: np.ndarray, k: int, filters: dict, ef_search: int) -> list[tuple[str, float]]: ...
    @abstractmethod
    def filter_ids(self, filters: dict) -> set[str] | None: ...
    @abstractmethod
    def all_payloads(self) -> list[dict]: ...
    @abstractmethod
    def count(self) -> int: ...
    def close(self) -> None:  # noqa: B027  (optional hook; default is a no-op)
        return None

    def get_payloads(self, hashes: list[str]) -> dict[str, dict]:
        want = set(hashes)
        return {p["chunk_hash"]: p for p in self.all_payloads() if p["chunk_hash"] in want}


# ---------------------------------------------------------------- FAISS + SQLite
class FaissStore(VectorStore):
    kind = "faiss"

    def __init__(self, path, dim, spec):
        super().__init__(path, dim, spec)
        self.path.mkdir(parents=True, exist_ok=True)
        # Streamlit runs each rerun in a fresh script thread but reruns of one session are sequential, so cross-thread use is safe.
        self.db = sqlite3.connect(str(self.path / "meta.sqlite"), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS chunks (row INTEGER, chunk_hash TEXT PRIMARY KEY, payload TEXT, "
                        "vec BLOB, therapeutic_area TEXT, doc_type TEXT, batch_lot TEXT, protocol_id TEXT)")
        if "protocol_id" not in {r[1] for r in self.db.execute("PRAGMA table_info(chunks)")}:  # migrate older collections
            self.db.execute("ALTER TABLE chunks ADD COLUMN protocol_id TEXT")
        self._idx = None
        self._rows: list[str] | None = None

    def upsert(self, payloads, vectors):
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO chunks (row, chunk_hash, payload, vec, therapeutic_area, doc_type, batch_lot, protocol_id) "
                "VALUES (-1,?,?,?,?,?,?,?)",
                [(p["chunk_hash"], json.dumps(p), np.asarray(v, np.float32).tobytes(),
                  p["therapeutic_area"], p["doc_type"], p["batch_lot"], p["protocol_id"]) for p, v in zip(payloads, vectors)])

    def finalize(self):
        import faiss
        rows = self.db.execute("SELECT chunk_hash, vec FROM chunks ORDER BY chunk_hash").fetchall()  # deterministic
        vecs = np.stack([np.frombuffer(b, np.float32) for _, b in rows]) if rows else np.zeros((0, self.dim), np.float32)
        idx, stats = build_faiss(vecs, self.spec)
        with self.db:
            self.db.executemany("UPDATE chunks SET row=? WHERE chunk_hash=?", [(i, h) for i, (h, _) in enumerate(rows)])
        faiss.write_index(idx, str(self.path / "index.faiss"))
        self.build_stats = stats
        self._idx, self._rows = idx, [h for h, _ in rows]

    def _load(self):
        if self._idx is None:
            import faiss
            self._idx = faiss.read_index(str(self.path / "index.faiss"))
            self._rows = [r[0] for r in self.db.execute("SELECT chunk_hash FROM chunks ORDER BY row")]

    def _where(self, filters):
        f = clean_filters(filters)
        return (" WHERE " + " AND ".join(f"{k}=?" for k in f), list(f.values())) if f else ("", [])

    def filter_ids(self, filters):
        w, a = self._where(filters)
        if not w:
            return None
        return {r[0] for r in self.db.execute("SELECT chunk_hash FROM chunks" + w, a)}

    def search(self, qvec, k, filters, ef_search):
        self._load()
        allowed = self.filter_ids(filters)
        rows = None
        if allowed is not None:
            pos = {h: i for i, h in enumerate(self._rows)}
            rows = {pos[h] for h in allowed if h in pos}
        return [(self._rows[r], s) for r, s in faiss_search(self._idx, qvec, k, rows, ef_search)]

    def all_payloads(self):
        return [json.loads(r[0]) for r in self.db.execute("SELECT payload FROM chunks ORDER BY chunk_hash")]

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def close(self):
        self.db.close()


# ---------------------------------------------------------------- ChromaDB
class ChromaStore(VectorStore):
    kind = "chroma"

    def __init__(self, path, dim, spec):
        super().__init__(path, dim, spec)
        import chromadb
        from chromadb.config import Settings
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path), settings=Settings(anonymized_telemetry=False))
        meta = {"hnsw:space": "cosine"}
        if spec.kind == "hnsw":
            meta.update({"hnsw:M": spec.M, "hnsw:construction_ef": spec.ef_construction, "hnsw:search_ef": spec.ef_search})
        self.col = self.client.get_or_create_collection("healthrag", metadata=meta)

    def upsert(self, payloads, vectors):
        t0 = time.perf_counter()
        for i in range(0, len(payloads), 200):
            ps = payloads[i:i + 200]
            self.col.upsert(ids=[p["chunk_hash"] for p in ps], documents=[p["text"] for p in ps],
                            embeddings=np.asarray(vectors[i:i + 200], np.float32).tolist(),
                            metadatas=[{k: v for k, v in p.items() if k != "text"} for p in ps])
        self.build_stats = {"index": self.spec.kind, "build_seconds": round(time.perf_counter() - t0, 4),
                            "memory_bytes": int(len(payloads) * self.dim * 4 * (1 + (self.spec.M * 2 / self.dim if self.spec.kind == "hnsw" else 0))),
                            "memory_estimated": True, "M": self.spec.M if self.spec.kind == "hnsw" else None,
                            "efConstruction": self.spec.ef_construction if self.spec.kind == "hnsw" else None,
                            "efSearch": self.spec.ef_search if self.spec.kind == "hnsw" else None, "vectors": len(payloads)}

    def finalize(self):
        pass

    @staticmethod
    def _where(filters):
        f = clean_filters(filters)
        if not f:
            return None
        items = [{k: v} for k, v in f.items()]
        return items[0] if len(items) == 1 else {"$and": items}

    def search(self, qvec, k, filters, ef_search):
        where = self._where(filters)
        n = self.col.count()
        if n == 0:
            return []
        if self.spec.kind == "flat":  # exact: brute-force IP over (filtered) stored vectors
            got = self.col.get(where=where, include=["embeddings"])
            if len(got["ids"]) == 0:
                return []
            m = np.asarray(got["embeddings"], np.float32)
            sc = m @ np.asarray(qvec, np.float32)
            order = sorted(range(len(sc)), key=lambda i: (-sc[i], got["ids"][i]))[:k]
            return [(got["ids"][i], float(sc[i])) for i in order]
        res = self.col.query(query_embeddings=[np.asarray(qvec, np.float32).tolist()], n_results=min(k, n), where=where)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def filter_ids(self, filters):
        where = self._where(filters)
        return None if where is None else set(self.col.get(where=where, include=[])["ids"])

    def all_payloads(self):
        got = self.col.get(include=["documents", "metadatas"])
        out = [{**m, "text": d} for m, d in zip(got["metadatas"], got["documents"])]
        return sorted(out, key=lambda p: p["chunk_hash"])

    def count(self):
        return self.col.count()


# ---------------------------------------------------------------- Qdrant
class QdrantStore(VectorStore):
    kind = "qdrant"
    COLLECTION = "healthrag"

    def __init__(self, path, dim, spec):
        super().__init__(path, dim, spec)
        from qdrant_client import QdrantClient, models
        self.m = models
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.path))
        if not self.client.collection_exists(self.COLLECTION):
            self.client.create_collection(
                self.COLLECTION,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                hnsw_config=models.HnswConfigDiff(m=spec.M, ef_construct=spec.ef_construction))

    @staticmethod
    def _pid(h: str) -> str:
        return str(uuid.UUID(h[:32]))

    def upsert(self, payloads, vectors):
        t0 = time.perf_counter()
        for i in range(0, len(payloads), 200):
            ps = payloads[i:i + 200]
            self.client.upsert(self.COLLECTION, points=[
                self.m.PointStruct(id=self._pid(p["chunk_hash"]), vector=np.asarray(v, np.float32).tolist(), payload=p)
                for p, v in zip(ps, vectors[i:i + 200])])
        self.build_stats = {"index": self.spec.kind, "build_seconds": round(time.perf_counter() - t0, 4),
                            "memory_bytes": int(len(payloads) * self.dim * 4), "memory_estimated": True,
                            "M": self.spec.M if self.spec.kind == "hnsw" else None,
                            "efConstruction": self.spec.ef_construction if self.spec.kind == "hnsw" else None,
                            "efSearch": self.spec.ef_search if self.spec.kind == "hnsw" else None, "vectors": len(payloads),
                            "note": "Qdrant local mode performs exact brute-force search; HNSW params apply to server mode only."}

    def finalize(self):
        pass

    def _filter(self, filters):
        f = clean_filters(filters)
        if not f:
            return None
        return self.m.Filter(must=[self.m.FieldCondition(key=k, match=self.m.MatchValue(value=v)) for k, v in f.items()])

    def search(self, qvec, k, filters, ef_search):
        res = self.client.query_points(  # local mode ignores search_params (always exact), so none are passed
            self.COLLECTION, query=np.asarray(qvec, np.float32).tolist(), limit=k, query_filter=self._filter(filters),
            with_payload=["chunk_hash"])
        return sorted(((p.payload["chunk_hash"], float(p.score)) for p in res.points), key=lambda x: (-x[1], x[0]))

    def filter_ids(self, filters):
        flt = self._filter(filters)
        if flt is None:
            return None
        ids, off = set(), None
        while True:
            pts, off = self.client.scroll(self.COLLECTION, scroll_filter=flt, limit=500, offset=off, with_payload=["chunk_hash"])
            ids.update(p.payload["chunk_hash"] for p in pts)
            if off is None:
                return ids

    def all_payloads(self):
        out, off = [], None
        while True:
            pts, off = self.client.scroll(self.COLLECTION, limit=500, offset=off, with_payload=True)
            out.extend(p.payload for p in pts)
            if off is None:
                return sorted(out, key=lambda p: p["chunk_hash"])

    def count(self):
        return self.client.count(self.COLLECTION).count

    def close(self):
        self.client.close()


STORE_CLASSES = {C.STORE_FAISS: FaissStore, C.STORE_CHROMA: ChromaStore, C.STORE_QDRANT: QdrantStore}


def open_store(choice: str, root: str | Path, dim: int, spec: IndexSpec) -> VectorStore:
    cls = STORE_CLASSES[choice]
    return cls(Path(root) / cls.kind, dim, spec)


def rebuild_atomic(choice: str, root: str | Path, payloads: list[dict], vectors: np.ndarray, spec: IndexSpec) -> VectorStore:
    """Build a complete new collection in a staging dir, then swap it in. Live data is untouched on failure."""
    cls = STORE_CLASSES[choice]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    live = root / cls.kind
    staging = root / f".{cls.kind}.staging-{os.getpid()}"
    trash = root / f".{cls.kind}.old-{os.getpid()}"
    for p in (staging, trash):
        shutil.rmtree(p, ignore_errors=True)
    store = None
    try:
        store = cls(staging, int(vectors.shape[1]), spec)
        if len(payloads):
            store.upsert(payloads, vectors)
        store.finalize()
        stats = dict(store.build_stats)
        store.close()
        store = None
        if live.exists():
            os.replace(live, trash)  # atomic rename
        os.replace(staging, live)     # atomic rename
        shutil.rmtree(trash, ignore_errors=True)
    except Exception:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        if trash.exists() and not live.exists():
            os.replace(trash, live)  # roll back
        raise
    new = cls(live, int(vectors.shape[1]), spec)
    new.build_stats = stats
    return new
