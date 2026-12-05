#!/usr/bin/env python3
"""PostToolUse hook: after a Python edit under src/, append a SHA-256 hash-chained audit entry and run pytest.

Entry = {ts, file, line_delta, pytest, prev_hash, hash}. No file contents, diffs or tool payloads are recorded.
hash = sha256(prev_hash + canonical_json(entry without hash)). Verify the chain with:  post_tool_audit.py --verify [log]
Exit 2 (feedback to Claude) if pytest fails.
"""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[1])
LOG = ROOT / "logs" / "claude_dev_audit.jsonl"
COUNTS = ROOT / "logs" / ".line_counts.json"
GENESIS = "0" * 64


def _digest(prev: str, entry: dict) -> str:
    return hashlib.sha256((prev + json.dumps(entry, sort_keys=True, separators=(",", ":"))).encode()).hexdigest()


def verify(path: Path | None = None) -> tuple[bool, str]:
    path = path or LOG  # resolved at call time
    prev = GENESIS
    for n, line in enumerate(path.read_text().splitlines(), 1) if path.exists() else []:
        rec = json.loads(line)
        h = rec.pop("hash")
        if rec["prev_hash"] != prev or _digest(prev, rec) != h:
            return False, f"chain broken at line {n}"
        prev = h
    return True, "ok"


def append_entry(rel_file: str, line_delta: int, pytest_status: str) -> dict:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # serialize concurrent appends so the chain stays linear
        f.seek(0)
        lines = [l for l in f.read().splitlines() if l.strip()]
        prev = json.loads(lines[-1])["hash"] if lines else GENESIS
        entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "file": rel_file,
                 "line_delta": line_delta, "pytest": pytest_status, "prev_hash": prev}
        entry["hash"] = _digest(prev, entry)
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry


def line_delta(path: Path, rel: str) -> int:
    counts = json.loads(COUNTS.read_text()) if COUNTS.exists() else {}
    now = len(path.read_text(encoding="utf-8", errors="replace").splitlines()) if path.exists() else 0
    delta = now - counts.get(rel, 0)
    counts[rel] = now
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    COUNTS.write_text(json.dumps(counts, sort_keys=True))
    return delta


def run_pytest() -> tuple[str, str]:
    py = ROOT / ".venv" / "bin" / "python"
    cmd = [str(py) if py.exists() else sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    except (subprocess.TimeoutExpired, OSError) as e:
        return "error", type(e).__name__
    return ("pass" if r.returncode == 0 else "fail"), "\n".join((r.stdout + r.stderr).splitlines()[-15:])


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        ok, msg = verify(Path(sys.argv[2]) if len(sys.argv) > 2 else LOG)
        print(msg)
        return 0 if ok else 1
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    f = str((payload.get("tool_input") or {}).get("file_path", ""))
    if not f.endswith(".py"):
        return 0
    path = Path(f) if os.path.isabs(f) else ROOT / f
    try:
        rel = str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return 0
    if not rel.startswith("src/"):
        return 0
    delta = line_delta(path, rel)
    status, tail = run_pytest()
    append_entry(rel, delta, status)
    if status != "pass":
        print(f"pytest {status.upper()} after editing {rel}:\n{tail}", file=sys.stderr)
        return 2
    print(f"audit+pytest ok ({rel}, {delta:+d} lines)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
