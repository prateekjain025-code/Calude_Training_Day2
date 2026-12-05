"""Stage 1: corpora ingestion & normalization (watermark strip, metadata, PHI redaction)."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import config as C
from .redact import redact

THERAPEUTIC_AREAS = {
    "oncology": ["oncology", "tumor", "carcinoma", "chemotherapy"],
    "cardiology": ["cardio", "heart failure", "hypertension", "myocardial"],
    "neurology": ["neuro", "alzheimer", "parkinson", "epilep"],
    "immunology": ["immuno", "rheumatoid", "psoriasis", "lupus"],
    "infectious disease": ["infect", "antiviral", "vaccine", "antibiotic"],
    "diabetes": ["diabet", "insulin", "glycemic", "hba1c"],
}
_RE_PROTOCOL = re.compile(r"\b((?:SOP-)?[A-Z]{2,5}-\d{3,5}(?:-[A-Z0-9]+)?)\b")  # keep in sync with triage_agent._PROTO
_RE_LOT = re.compile(r"(?i)\b(?:batch[\s_-]*)?lot[\s_#:-]*(?:no\.?|number)?[\s:#-]*([A-Z]{1,3}\d{4,8})(?:-[A-Z0-9]+)?\b")
_RE_DATE = re.compile(r"(?i)effective(?:\s+date)?[:\s]+(\d{4}-\d{2}-\d{2})")
_WATERMARK = re.compile(r"(?i)^\s*(confidential|draft|do not copy|property of .*|page \d+( of \d+)?)\s*$")


@dataclass
class Document:
    doc_id: str
    text: str
    doc_type: str  # protocol | sop | log
    source: str
    metadata: dict = field(default_factory=dict)
    redactions: dict = field(default_factory=dict)
    raw_text: str = ""  # extracted text BEFORE boilerplate stripping, already PHI-redacted (for the X-Ray inspector only)


def strip_boilerplate(pages: list[str]) -> str:
    """Remove watermark lines and headers/footers repeated on >=50% of pages."""
    line_pages: Counter = Counter()
    for p in pages:
        for ln in {l.strip() for l in p.splitlines() if l.strip()}:
            line_pages[ln] += 1
    threshold = max(2, len(pages) // 2 + (len(pages) % 2)) if len(pages) > 1 else 10**9
    out = []
    for p in pages:
        keep = [l for l in p.splitlines()
                if not _WATERMARK.match(l) and line_pages[l.strip()] < threshold]
        out.append("\n".join(keep))
    return "\n".join(out)


def extract_metadata(text: str, fallback_name: str = "") -> dict:
    low = text.lower()
    area = "general"
    best = 0
    for name, kws in THERAPEUTIC_AREAS.items():  # deterministic dict order
        score = sum(low.count(k) for k in kws)
        if score > best:
            area, best = name, score
    proto = _RE_PROTOCOL.search(text) or _RE_PROTOCOL.search(fallback_name)
    lot = _RE_LOT.search(text)
    date = _RE_DATE.search(text)
    return {
        "protocol_id": proto.group(1) if proto else "",
        "therapeutic_area": area,
        "batch_lot": lot.group(1).upper() if lot else "",
        "effective_date": date.group(1) if date else "",
    }


def _read_pdf(path: Path) -> tuple[str, str]:
    from pypdf import PdfReader
    pages = [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    return "\n".join(pages), strip_boilerplate(pages)


def _read_docx(path: Path) -> tuple[str, str]:
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:  # keep dosage tables as pipe rows
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    raw = "\n".join(parts)
    return raw, strip_boilerplate([raw])


def _read_log(path: Path) -> list[tuple[str, str, dict]]:
    """Each JSON/CSV record becomes one document (logical unit = one deviation/safety record)."""
    recs: list[dict] = []
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        recs = data if isinstance(data, list) else data.get("records", [data])
    else:
        with path.open(newline="", encoding="utf-8") as f:
            recs = list(csv.DictReader(f))
    out = []
    for i, r in enumerate(recs):
        rid = str(r.get("id") or r.get("deviation_id") or r.get("case_id") or i)
        out.append((f"{path.stem}:{rid}", "\n".join(f"{k}: {v}" for k, v in r.items()), r))
    return out


def _finalize(doc_id: str, text: str, doc_type: str, source: str, rec: dict | None = None, raw: str | None = None) -> Document:
    meta = extract_metadata(text, doc_id if doc_type != "log" else "")
    for k in ("protocol_id", "therapeutic_area", "batch_lot", "effective_date"):  # structured fields win
        if rec and rec.get(k):
            meta[k] = redact(str(rec[k]))[0]
    if meta.get("batch_lot"):  # same normalization as the regex path: uppercase base lot, drop -NN suffix
        meta["batch_lot"] = re.sub(r"-[A-Z0-9]+$", "", meta["batch_lot"].upper())
    clean, counts = redact(text)  # redact BEFORE chunking
    if meta.get("batch_lot"):
        meta["batch_lot"] = meta["batch_lot"].upper()
    doc_id = redact(doc_id)[0]  # ids derived from record fields may carry PHI
    meta["doc_type"] = doc_type
    meta["source"] = source
    return Document(doc_id, clean, doc_type, source, meta, counts, redact(raw)[0] if raw is not None else clean)


def ingest_corpora(root: str | Path, corpora: list[str] | None = None) -> list[Document]:
    """Ingest the selected corpora under root; deterministic (sorted) order."""
    root = Path(root)
    corpora = corpora or C.CORPORA
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        ext = path.suffix.lower()
        if ext in (".pdf", ".docx") and C.CORPUS_PROTOCOLS in corpora:
            raw, text = _read_pdf(path) if ext == ".pdf" else _read_docx(path)
            docs.append(_finalize(rel, text, "protocol", rel, raw=raw))
        elif ext in (".md", ".markdown") and C.CORPUS_SOPS in corpora:
            raw = path.read_text(encoding="utf-8")
            text = re.sub(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", r"\1", raw)  # obsidian links
            text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)  # frontmatter
            docs.append(_finalize(rel, text, "sop", rel, raw=raw))
        elif ext in (".json", ".csv") and C.CORPUS_LOGS in corpora:
            for did, text, rec in _read_log(path):
                docs.append(_finalize(f"{rel}#{did}", text, "log", rel, rec))
    return docs
