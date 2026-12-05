"""HyDE (Hypothetical Document Embeddings): an LLM drafts hypothetical passages, which are embedded to search the real index.

Safety model: a "hypothesis" is only a draft of what a controlled document might say. It is unverified LLM text: never evidence,
never cited, never passed to the answer generator. Its confidence is MEASURED (best cosine similarity to a real indexed chunk),
not self-reported by the model. The query must already be PHI-redacted and triage-approved.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .llm import LLMError
from .redact import redact

HYDE_SYSTEM = (
    "You write HYPOTHETICAL reference passages for retrieval (HyDE). Given a question about pharma clinical/quality documents, draft "
    "{n} short, distinct passages (2-4 sentences each) in the style of different controlled documents (1: SOP, 2: clinical protocol, "
    "3: batch or safety log entry) that would plausibly answer it. They are drafts used only to search an index. Never diagnose, "
    "recommend patient treatment or doses, or make regulatory determinations. Do not invent specific numbers if unsure. "
    'Reply with JSON only: {{"hypotheses": ["...", "...", "..."]}}'
)
MAX_PASSAGE_CHARS = 1200


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=MAX_PASSAGE_CHARS)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)  # best cosine similarity to a real indexed chunk
    top_chunk: str = ""  # 12-char hash of the best-matching real chunk
    top_doc: str = ""
    top_preview: str = ""


class HydeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    fallback: bool = False  # True: no usable LLM output, plain retrieval was used
    reason: str = ""
    model: str = ""


class _LLMOut(BaseModel):
    model_config = ConfigDict(extra="ignore")
    hypotheses: list[str] = Field(min_length=1)


def _parse(raw: str, n: int) -> list[str]:
    m = re.search(r"\{.*\}", raw, flags=re.S)  # tolerate prose or code fences around the JSON
    out = _LLMOut.model_validate(json.loads(m.group(0) if m else raw))
    texts = []
    for t in out.hypotheses:
        t = redact(str(t).strip()[:MAX_PASSAGE_CHARS])[0]  # PHI never goes back to the embedder
        if t and t not in texts:
            texts.append(t)
    return texts[:n]


def generate_hypotheses(redacted_query: str, llm, n: int = 3) -> HydeResult:
    """One LLM call -> up to n validated, redacted passages. Any failure degrades to plain retrieval (fallback=True)."""
    if llm is None:
        return HydeResult(fallback=True, reason="no LLM key: plain retrieval")
    model = getattr(llm, "model", "")
    try:
        raw = llm.chat(HYDE_SYSTEM.format(n=n), f"Question: {redacted_query}", max_tokens=900, temperature=0.7)
        texts = _parse(raw, n)
    except LLMError as e:
        return HydeResult(fallback=True, reason=f"LLM unavailable ({e})", model=model)
    except (ValueError, ValidationError):  # JSONDecodeError is a ValueError
        return HydeResult(fallback=True, reason="invalid LLM output: plain retrieval", model=model)
    if not texts:
        return HydeResult(fallback=True, reason="empty LLM output: plain retrieval", model=model)
    return HydeResult(hypotheses=[Hypothesis(text=t) for t in texts], model=model)


def score_hypotheses(pipe, result: HydeResult, filters: dict | None = None, top: int = 3) -> HydeResult:
    """Measure each hypothesis against the real index and keep the `top` by confidence (ties: chunk hash, for determinism)."""
    scored = []
    for h in result.hypotheses:
        best = pipe.dense_for_text(h.text, filters, 1, as_query=False)
        if not best:
            scored.append(h)
            continue
        ch, sc = best[0]
        p = pipe.chunk_payload(ch) or {}
        scored.append(h.model_copy(update={"confidence": round(min(1.0, max(0.0, float(sc))), 4), "top_chunk": ch[:12],
                                           "top_doc": p.get("doc_id", ""), "top_preview": p.get("text", "")[:160]}))
    scored.sort(key=lambda h: (-h.confidence, h.top_chunk))
    return result.model_copy(update={"hypotheses": scored[:top]})
