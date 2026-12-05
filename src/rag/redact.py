"""Deterministic regex PHI/PII redaction. Known limit: unlabeled free-text names (e.g. 'Jane Doe' with no
patient/title/label cue) need NER and are NOT detected; do not rely on regex alone for free text.

 Runs before chunking, embedding, LLM calls and logging."""
from __future__ import annotations

import re

# Order matters: more specific patterns first.
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_NAME = r"(?:[A-Z][a-z]+(?:[-'][A-Z][a-z]+)*|[A-Z]{2,}(?:-[A-Z]{2,})*)"  # Capitalized or ALLCAPS, hyphens allowed
_NAMES = _NAME + r"(?:\s+" + _NAME + r"){1,2}"
_ANYNAME = r"[A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+){1,2}"  # any case; only used after an explicit label
# Order matters: more specific patterns first.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN", re.compile(r"(?i)\bSSN[:#\s]*\d[\d \-]{7,}\d|\b\d{3}[- ]\d{2}[- ]\d{4}\b")),
    ("MRN", re.compile(r"(?i)\b(?:MRN|medical record(?: number| no\.?)?)[:#\s]*[A-Z0-9-]*\d[A-Z0-9-]*\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("PHONE", re.compile(r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?\(?\d{2,4}\)?[\s.-]\d{3,4}[\s.-]\d{3,4}\b|\b\d{10}\b")),
    ("DOB", re.compile(r"(?i)\b(?:DOB|date of birth|born)[:\s]*(?:\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|" + _MONTH + r"\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+" + _MONTH + r"\.?\s+\d{4})")),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+" + _NAME + r"(?:\s+" + _NAME + r")*\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|Way)\b\.?")),
    ("ZIP", re.compile(r"\b\d{5}-\d{4}\b|(?<=\b[A-Z]{2}\s)\d{5}\b")),
    # explicit label (patient_name:, Patient name -, subject name:) => name in any case
    ("PATIENT_NAME", re.compile(r"(?i:\b(?:patient|subject|pt)[_ ]?name)\s*[:\-=]\s*" + _ANYNAME)),
    # keyword + Capitalized/ALLCAPS name (case-insensitive keyword only)
    ("PATIENT_NAME", re.compile(r"\b(?i:patient|subject name|pt\.?)[:\s]+(?:(?:Mr|Mrs|Ms|Dr)\.?\s+)?" + _NAMES + r"\b")),
    ("TITLED_NAME", re.compile(r"\b(?i:mr|mrs|ms|miss)\.?\s+[A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+)?\b")),
    ("TITLED_NAME", re.compile(r"\b(?i:dr|prof)\.?\s+" + _NAME + r"(?:\s+" + _NAME + r")?\b")),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return (redacted_text, counts_by_type). Idempotent."""
    counts: dict[str, int] = {}
    for label, pat in _PATTERNS:
        text, n = pat.subn(f"[REDACTED_{label}]", text)
        if n:
            counts[label] = counts.get(label, 0) + n
    return text, counts


def contains_phi(text: str) -> bool:
    return bool(redact(text)[1])
