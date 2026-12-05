"""Runtime OpenRouter telemetry: tokens, cost, latency per call. Stores NO prompts, completions, keys or PHI."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

_lock = threading.Lock()
FIELDS = ("ts", "purpose", "model", "status", "http_status", "latency_ms", "prompt_tokens", "completion_tokens", "total_tokens", "cost_usd")


class Telemetry:
    """Append-only JSONL (optional) + in-memory view. Every record contains only numeric/enum metadata."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mem: list[dict] = []

    def record(self, *, purpose: str, model: str, status: str, latency_ms: float, http_status: int | None = None,
               prompt_tokens: int = 0, completion_tokens: int = 0, cost_usd: float | None = None) -> dict:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "purpose": str(purpose)[:32], "model": str(model)[:80],
               "status": status, "http_status": http_status, "latency_ms": round(float(latency_ms), 1),
               "prompt_tokens": int(prompt_tokens or 0), "completion_tokens": int(completion_tokens or 0),
               "total_tokens": int(prompt_tokens or 0) + int(completion_tokens or 0),
               "cost_usd": None if cost_usd is None else round(float(cost_usd), 8)}
        with _lock:
            self._mem.append(rec)
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def read(self, limit: int = 500) -> list[dict]:
        if self.path and self.path.exists():
            rows = []
            for line in self.path.read_text(encoding="utf-8").splitlines()[-limit:]:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a torn line must not break the viewer
            return rows
        return self._mem[-limit:]


def summarize(rows: list[dict]) -> dict:
    """Totals overall and per (purpose, model)."""
    total = {"calls": len(rows), "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0, "errors": 0,
             "cost_reported_calls": 0}
    by: dict[tuple, dict] = {}
    for r in rows:
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            total[k] += r.get(k, 0) or 0
        if r.get("cost_usd") is not None:
            total["cost_usd"] += r["cost_usd"]
            total["cost_reported_calls"] += 1
        total["errors"] += r.get("status") != "ok"
        g = by.setdefault((r.get("purpose", ""), r.get("model", "")), {"purpose": r.get("purpose", ""), "model": r.get("model", ""), "calls": 0,
                                                                         "total_tokens": 0, "cost_usd": 0.0, "avg_latency_ms": 0.0})
        g["calls"] += 1
        g["total_tokens"] += r.get("total_tokens", 0) or 0
        g["cost_usd"] += r.get("cost_usd") or 0.0
        g["avg_latency_ms"] += r.get("latency_ms", 0.0) or 0.0
    for g in by.values():
        g["avg_latency_ms"] = round(g["avg_latency_ms"] / g["calls"], 1)
        g["cost_usd"] = round(g["cost_usd"], 8)
    total["cost_usd"] = round(total["cost_usd"], 8)
    return {"total": total, "by_purpose_model": sorted(by.values(), key=lambda g: (g["purpose"], g["model"]))}
