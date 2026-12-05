"""Stage 4: embedding generation. L2-normalized vectors, cached by (model, chunk_hash)."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import httpx
import numpy as np

from . import config as C
from .fallbacks import HASH_DIM, hash_embed, l2_normalize

OPENROUTER_EMB_URL = "https://openrouter.ai/api/v1/embeddings"
OPENROUTER_EMB_MODEL = "openai/text-embedding-3-small"
BGE_MODEL = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingCache:
    """SQLite cache keyed by (model, chunk_hash) to eliminate duplicate API/model calls."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)  # see stage6_store: sequential reruns in Streamlit
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (model TEXT, chunk_hash TEXT, dim INT, vec BLOB, "
                        "PRIMARY KEY (model, chunk_hash))")
        self.hits = 0
        self.misses = 0

    def get(self, model: str, hashes: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(hashes), 500):
            part = hashes[i:i + 500]
            q = ",".join("?" * len(part))
            for h, blob in self.db.execute(f"SELECT chunk_hash, vec FROM emb WHERE model=? AND chunk_hash IN ({q})",
                                           [model, *part]):
                found[h] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put(self, model: str, items: dict[str, np.ndarray]) -> None:
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?,?,?,?)",
                                [(model, h, len(v), np.asarray(v, np.float32).tobytes()) for h, v in items.items()])

    def close(self):
        self.db.close()


class Embedder:
    """Resolves the UI choice to a concrete backend; degrades to the hash embedder if allowed."""

    def __init__(self, choice: str, api_key: str | None = None, offline_ok: bool = True,
                 http: httpx.Client | None = None, telemetry=None, sleep=None):
        self.choice = choice
        self.telemetry = telemetry
        self._sleep = sleep  # injectable retry sleeper
        self._api_key = api_key  # held in memory only; never logged/persisted
        self.offline_ok = offline_ok
        self.uses_bm25 = choice == C.EMB_HYBRID
        self.fallback_reason: str | None = None
        self.api_calls = 0
        self._http = http
        self._st = None
        self.model_id = self._initial_model()

    def _initial_model(self) -> str:
        if self.choice == C.EMB_OPENROUTER:
            if self._api_key:
                return f"openrouter:{OPENROUTER_EMB_MODEL}"
            return self._fallback("no OpenRouter API key provided")
        return f"local:{BGE_MODEL}"

    def _fallback(self, reason: str) -> str:
        if not self.offline_ok:
            raise RuntimeError(f"Embedding backend unavailable: {reason}")
        self.fallback_reason = reason
        self.model_id = f"hash-{HASH_DIM}"
        return self.model_id

    @property
    def is_fallback(self) -> bool:
        return self.model_id.startswith("hash-")

    def _local(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(BGE_MODEL, device="cpu")
        return self._st

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        """Encode; on backend failure switch the whole embedder to the fallback and retry."""
        if self.is_fallback:
            return hash_embed(texts)
        try:
            if self.model_id.startswith("openrouter:"):
                return l2_normalize(self._openrouter(texts))
            if query:
                texts = [BGE_QUERY_PREFIX + t for t in texts]
            return l2_normalize(self._local().encode(texts, batch_size=16, normalize_embeddings=False))
        except Exception as e:  # network/model errors -> deterministic degrade
            self._fallback(f"{type(e).__name__}: {str(e)[:120]}")  # never include request headers/key
            return hash_embed(texts)

    def _openrouter(self, texts: list[str]) -> np.ndarray:
        client = self._http or httpx.Client(timeout=30.0)
        out = []
        for i in range(0, len(texts), 64):
            batch = texts[i:i + 64]
            t0 = time.perf_counter()
            for attempt in range(3):
                r = client.post(OPENROUTER_EMB_URL, headers={"Authorization": f"Bearer {self._api_key}"},
                                json={"model": OPENROUTER_EMB_MODEL, "input": batch})
                self.api_calls += 1
                if r.status_code in (429, 500, 502, 503) and attempt < 2:
                    (self._sleep or time.sleep)(2 ** attempt)
                    continue
                r.raise_for_status()
                break
            payload = r.json()
            data = sorted(payload["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
            if self.telemetry is not None:
                u = payload.get("usage") or {}
                self.telemetry.record(purpose="embedding", model=OPENROUTER_EMB_MODEL, status="ok", http_status=r.status_code,
                                      latency_ms=(time.perf_counter() - t0) * 1000, prompt_tokens=u.get("prompt_tokens", 0),
                                      cost_usd=u.get("cost"))
        return np.asarray(out, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.encode([text], query=True)[0]


def embed_chunks(chunks, embedder: Embedder, cache: EmbeddingCache) -> tuple[np.ndarray, dict]:
    """Embed chunks, using the cache. Returns (matrix aligned to chunks, stats)."""
    t0 = time.perf_counter()
    for _ in range(2):  # second pass only if the backend degraded mid-run
        model = embedder.model_id
        hashes = [c.chunk_hash for c in chunks]
        cached = cache.get(model, hashes)
        missing = [c for c in chunks if c.chunk_hash not in cached]
        if missing:
            vecs = embedder.encode([c.text for c in missing])
            if embedder.model_id != model:  # degraded; redo with the new model id
                continue
            cache.put(model, {c.chunk_hash: v for c, v in zip(missing, vecs)})
            cached.update({c.chunk_hash: v for c, v in zip(missing, vecs)})
        break
    cache.hits += len(chunks) - len(missing)
    cache.misses += len(missing)
    mat = l2_normalize(np.stack([cached[c.chunk_hash] for c in chunks])) if chunks else np.zeros((0, HASH_DIM), np.float32)
    return mat, {"embedder": embedder.choice, "model_used": embedder.model_id, "fallback_reason": embedder.fallback_reason,
                 "dim": int(mat.shape[1]), "cache_hits": len(chunks) - len(missing), "cache_misses": len(missing),
                 "api_calls": embedder.api_calls, "seconds": round(time.perf_counter() - t0, 3)}
