"""Offline-safe fallbacks: deterministic hash embedder (no model download, no network)."""
from __future__ import annotations

import hashlib
import re

import numpy as np

HASH_DIM = 384
_WORD = re.compile(r"[a-z0-9][a-z0-9_.\-/]*")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def hash_embed(texts: list[str], dim: int = HASH_DIM) -> np.ndarray:
    """Signed feature-hashing bag of words + bigrams. Deterministic across processes."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        words = _WORD.findall(t.lower())
        feats = words + [a + "_" + b for a, b in zip(words, words[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            out[i, h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    return l2_normalize(out)
