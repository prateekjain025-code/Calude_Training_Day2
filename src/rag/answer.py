"""Grounded answer generation: citations, mandatory disclaimer, insufficient-evidence refusal."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config as C
from .llm import LLMError

DISCLAIMER = ("Informational synthesis of controlled documents only. Not medical advice, diagnosis, or a regulatory "
              "determination. Verify against the source document.")
INSUFFICIENT = "Insufficient evidence in the indexed documents to answer this question."
SYSTEM = ("You are an informational assistant for pharma clinical/quality documents. Answer ONLY from the numbered context. "
          "Cite sources as [id] using the 12-character ids given. Never diagnose, recommend patient treatment, or make "
          "regulatory determinations. Do not add facts, doses, tolerances or interactions not in the context. "
          "If the context does not answer, say: " + INSUFFICIENT)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)  # full chunk_hashes
    mode: str = "llm"  # llm | extractive | insufficient | refused
    model: str = ""


def _short(h: str) -> str:
    return h[:12]


def sufficient(hits, min_score: float = C.ABSTAIN_THRESHOLD, min_bm25: float = C.EXACT_CODE_BM25_MIN) -> bool:
    """Evidence gate: a strong dense OR strong lexical (rare-term/code) match on any top hit."""
    for h in hits[:3]:
        ch = h.channels
        if ch.get("dense", {}).get("score", 0.0) >= min_score or ch.get("bm25", {}).get("score", 0.0) >= min_bm25:
            return True
    return False


def generate_answer(query: str, hits, llm=None, min_score: float = C.ABSTAIN_THRESHOLD) -> Answer:
    """`query` must already be redacted by triage."""
    if not sufficient(hits, min_score):
        return Answer(f"{INSUFFICIENT}\n\n{DISCLAIMER}", [], "insufficient")
    ids = {_short(h.chunk_hash): h for h in hits}
    if llm is None:
        body = "\n\n".join(f"[{_short(h.chunk_hash)}] ({h.metadata.get('doc_id', '')} / {h.metadata.get('section', '')})\n{h.text}"
                           for h in hits)
        return Answer(f"Extractive results (no LLM key provided):\n\n{body}\n\n{DISCLAIMER}", [h.chunk_hash for h in hits], "extractive")
    ctx = "\n\n".join(f"[{_short(h.chunk_hash)}] ({h.metadata.get('doc_id', '')}, section: {h.metadata.get('section', '')})\n{h.text}"
                      for h in hits)
    try:
        text = llm.chat(SYSTEM, f"Context:\n{ctx}\n\nQuestion: {query}").strip()
    except LLMError as e:
        body = "\n\n".join(f"[{_short(h.chunk_hash)}] {h.text}" for h in hits)
        return Answer(f"LLM unavailable ({e}). Extractive results:\n\n{body}\n\n{DISCLAIMER}", [h.chunk_hash for h in hits], "extractive")
    if INSUFFICIENT.lower() in text.lower():  # model itself found no support: no citations, no sources list
        return Answer(f"{INSUFFICIENT}\n\n{DISCLAIMER}", [], "insufficient", getattr(llm, "model", ""))
    cited = [ids[c] for c in dict.fromkeys(re.findall(r"\[([0-9a-f]{12})\]", text)) if c in ids]
    if not cited:  # uncited generation is not allowed: fall back to sources list
        cited = list(hits)
        text += "\n\n(Sources: " + ", ".join(f"[{_short(h.chunk_hash)}]" for h in cited) + ")"
    if DISCLAIMER not in text:
        text += f"\n\n{DISCLAIMER}"
    return Answer(text, [h.chunk_hash for h in cited], "llm", getattr(llm, "model", ""))
