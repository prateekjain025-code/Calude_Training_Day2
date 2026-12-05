"""Append-only JSONL audit trail. Stores redacted queries only; never keys or raw PHI."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from .redact import redact

_KEY = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")
_lock = threading.Lock()


def _scrub(s: str) -> str:
    return _KEY.sub("[REDACTED_KEY]", redact(s)[0])


class AuditLog:
    def __init__(self, path: str | Path = "state/audit.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, *, query: str, route: str, refused: bool, refuse_reason: str | None, contains_phi: bool,
               redactions: dict, config_hash: str, filters: dict, chunk_hashes: list[str], model: str,
               answer_mode: str, answer: str = "") -> dict:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "query_redacted": _scrub(query),
               "route": route, "refused": refused, "refuse_reason": refuse_reason, "contains_phi": contains_phi,
               "redactions": redactions, "config_hash": config_hash, "filters": filters, "chunk_hashes": chunk_hashes,
               "model": model, "answer_mode": answer_mode, "answer_sha256": hashlib.sha256(answer.encode()).hexdigest()[:16]}
        with _lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def read(self, limit: int = 200) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(l) for l in lines if l.strip()]
