#!/usr/bin/env python3
"""PreToolUse guard for Write | Edit | Bash. Deterministic: exit 2 blocks the call (stderr is shown to Claude).

Blocks: hardcoded OpenRouter keys, unredacted PHI-like patterns outside synthetic-data paths, destructive DB operations.
Never echoes the matched text (so a blocked secret is not copied into logs).
"""
import json
import re
import sys

KEY_PATTERNS = [
    re.compile(r"sk-or-v1-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"sk-or-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)(?:openrouter|api)[_-]?key\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]"),
]
PHI_PATTERNS = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("MRN", re.compile(r"(?i)\bMRN[:#\s]*[A-Z0-9-]*\d{5,}\b")),
    ("email", re.compile(r"\b[\w.+-]+@(?!example\.(?:com|org)\b)[\w-]+\.[\w.]+\b")),
    ("phone", re.compile(r"(?<!\w)\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("dob", re.compile(r"(?i)\b(?:DOB|date of birth)[:\s]*\d{1,4}[-/]\d{1,2}[-/]\d{1,4}")),
]
DESTRUCTIVE = [
    ("DROP", re.compile(r"(?i)\bdrop\s+(?:table|database|schema|collection|index)\b")),
    ("TRUNCATE", re.compile(r"(?i)\btruncate\s+table\b")),
    ("DELETE-all", re.compile(r"(?i)\bdelete\s+from\s+\w+\s*(?:;|$|\")")),
    ("delete_collection", re.compile(r"\.(?:delete_collection|drop_collection|delete_database)\s*\(")),
    ("rm-db", re.compile(r"\brm\s+(?:-[a-zA-Z]+\s+)*\S*(?:state|\.sqlite3?|\.db|chroma|qdrant|\.faiss)\b")),
]
# Synthetic-fixture locations may contain PHI-LIKE patterns (never real keys or destructive ops).
PHI_ALLOWED_PATHS = ("scripts/generate_synthetic_corpus.py", "tests/", "data/synthetic", "src/rag/redact.py")


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    tool = payload.get("tool_name", "")
    inp = payload.get("tool_input", {}) or {}
    path = str(inp.get("file_path", ""))
    if tool == "Bash":
        text = str(inp.get("command", ""))
    else:
        text = " ".join(str(inp.get(k, "")) for k in ("content", "new_string"))
        text += " " + " ".join(str(e.get("new_string", "")) for e in inp.get("edits", []) if isinstance(e, dict))
    for pat in KEY_PATTERNS:
        if pat.search(text):
            print("BLOCKED [pre_tool_guard]: hardcoded OpenRouter key/secret. Keys come only from the Streamlit "
                  "sidebar (st.session_state). In tests, build fake keys from concatenated fragments.", file=sys.stderr)
            return 2
    for name, pat in DESTRUCTIVE:
        if pat.search(text):
            print(f"BLOCKED [pre_tool_guard]: destructive database operation ({name}). Use the app's atomic rebuild instead.",
                  file=sys.stderr)
            return 2
    if tool == "Bash" or not any(p in path for p in PHI_ALLOWED_PATHS):
        for name, pat in PHI_PATTERNS:
            if pat.search(text):
                print(f"BLOCKED [pre_tool_guard]: unredacted PHI-like pattern ({name}) outside synthetic-data paths "
                      "(scripts/generate_synthetic_corpus.py, tests/, data/synthetic). Use the Write tool on those paths.",
                      file=sys.stderr)
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
