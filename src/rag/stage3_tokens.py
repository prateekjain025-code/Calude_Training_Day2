"""Stage 3: tokenization & lexical prep, token budget accounting, dual representations."""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config as C

# Clinical-safe stopwords: negations/quantifiers (no, not, without, any, all, only...) are KEPT.
STOPWORDS = frozenset("""a an and are as at be been being by for from has have had in into is it its of on or
that the their then there these this those to was were will with which who whom while we you your i he she they
them his her our can could may might would should shall do does did so such than too very""".split())

# Biomedical synonym normalization so lexical search matches clinical synonyms.
SYNONYMS = [
    (re.compile(r"(?i)shortness of breath"), "dyspnea"),
    (re.compile(r"(?i)heart attack"), "myocardial infarction"),
    (re.compile(r"(?i)high blood pressure"), "hypertension"),
    (re.compile(r"(?i)low blood pressure"), "hypotension"),
    (re.compile(r"(?i)\bAEs?\b"), "adverse event"),
    (re.compile(r"(?i)\bSAEs?\b"), "serious adverse event"),
]

# Exact-match tokens that must never be stemmed: lot codes, protocol IDs, doses, drug-code-like tokens.
_PROTECTED = re.compile(r"^(?:[a-z]{1,5}-?\d{2,}[a-z0-9\-]*|\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?(?:mg|mcg|ml|%|eu/mg|g|kg)?)$")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/%]*")

_stemmer = None


def _porter():
    global _stemmer
    if _stemmer is None:
        from nltk.stem import PorterStemmer
        _stemmer = PorterStemmer()
    return _stemmer


def lexical_tokens(text: str) -> list[str]:
    """Stemmed tokens (Porter) with stopwords removed; codes/doses preserved verbatim."""
    for pat, rep in SYNONYMS:
        text = pat.sub(rep, text)
    out = []
    for w in _WORD.findall(text.lower()):
        w = w.strip(".-/")
        if not w or w in STOPWORDS:
            continue
        out.append(w if _PROTECTED.match(w) else _porter().stem(w))
    return out


def exact_tokens(text: str) -> list[str]:
    """Verbatim identifiers (drug/lot/protocol codes) for exact-match lookup."""
    return sorted({w for w in _WORD.findall(text.lower()) if _PROTECTED.match(w.strip(".-/")) and any(c.isdigit() for c in w)})


@dataclass
class Tokenizer:
    name: str
    backend: str  # tiktoken | hf | porter
    _enc: object = None
    fallback: bool = False  # True if requested tokenizer was unavailable

    def encode(self, text: str) -> list[int]:
        if self.backend == "tiktoken":
            return self._enc.encode(text, disallowed_special=())
        if self.backend == "hf":
            return self._enc.encode(text, add_special_tokens=False)
        return self._enc.encode(text, disallowed_special=())  # porter: ids via cl100k

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def count(self, text: str) -> int:
        if self.backend == "porter":
            return len(lexical_tokens(text))
        return len(self.encode(text))


_CACHE: dict[str, Tokenizer] = {}


def get_tokenizer(choice: str) -> Tokenizer:
    if choice in _CACHE:
        return _CACHE[choice]
    import tiktoken
    tok: Tokenizer
    try:
        if choice in (C.TOK_CL100K, C.TOK_O200K):
            enc = "cl100k_base" if choice == C.TOK_CL100K else "o200k_base"
            tok = Tokenizer(choice, "tiktoken", tiktoken.get_encoding(enc))
        elif choice in (C.TOK_BGE, C.TOK_QWEN):
            from transformers import AutoTokenizer
            repo = choice.split("(")[1].rstrip(")")
            tok = Tokenizer(choice, "hf", AutoTokenizer.from_pretrained(repo))
        else:
            tok = Tokenizer(choice, "porter", tiktoken.get_encoding("cl100k_base"))
    except Exception:  # offline / download failure -> deterministic fallback
        try:
            tok = Tokenizer(choice, "tiktoken", tiktoken.get_encoding("cl100k_base"), fallback=True)
        except Exception:
            tok = Tokenizer(choice, "ws", _WhitespaceEnc(), fallback=True)
            tok.backend = "tiktoken"
    _CACHE[choice] = tok
    return tok


class _WhitespaceEnc:
    """Last-resort encoder: one id per whitespace token (hash-free, stable)."""
    def __init__(self):
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}

    def encode(self, text, **_):
        ids = []
        for w in text.split(" "):
            i = self._vocab.setdefault(w, len(self._vocab))
            self._inv[i] = w
            ids.append(i)
        return ids

    def decode(self, ids):
        return " ".join(self._inv[i] for i in ids)


@dataclass
class ChunkRepr:
    chunk_hash: str
    subword_ids: list[int]
    stems: list[str]
    exact: list[str]
    token_count: int
    budget: int
    over_budget: bool


def build_representations(chunks, tok: Tokenizer, budget: int) -> tuple[dict[str, ChunkRepr], dict]:
    """Dual representation per chunk + budget accounting. Returns ({hash: repr}, stats)."""
    reprs: dict[str, ChunkRepr] = {}
    total = over = 0
    for c in chunks:
        ids = tok.encode(c.text)
        n = tok.count(c.text)
        total += n
        r = ChunkRepr(c.chunk_hash, ids, lexical_tokens(c.text), exact_tokens(c.text), n, budget, n > budget)
        over += r.over_budget
        reprs[c.chunk_hash] = r
    stats = {"tokenizer": tok.name, "fallback": tok.fallback, "chunks": len(reprs), "total_tokens": total,
             "over_budget": over, "avg_tokens": round(total / max(1, len(reprs)), 1), "budget": budget}
    return reprs, stats
