"""UI uploads: parse in a throwaway temp dir, persist ONLY the PHI-redacted text (never the raw file), then ingest like any corpus."""
from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from pathlib import Path

from . import config as C
from .stage1_ingest import ingest_corpora

ALLOWED_EXT = (".pdf", ".docx", ".md", ".markdown", ".json", ".csv")
MAX_BYTES = 20 * 1024 * 1024


def save_redacted_uploads(files: list[tuple[str, bytes]], dest: str | Path) -> dict:
    """files: [(filename, bytes)]. Returns {"saved": [names], "skipped": [(name, reason)], "chunks_docs": int}.
    Stored as redacted Markdown under `dest`; the stored doc type is therefore 'sop' (original type/format is not preserved)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    saved, skipped, n_docs = [], [], 0
    for name, data in files:
        safe = Path(name).name  # strip any directory component (path traversal)
        ext = Path(safe).suffix.lower()
        if ext not in ALLOWED_EXT:
            skipped.append((safe, "unsupported type"))
            continue
        if len(data) > MAX_BYTES:
            skipped.append((safe, "file too large (20 MB max)"))
            continue
        tmp = Path(tempfile.mkdtemp(prefix="healthrag-up-"))
        try:
            (tmp / f"in{ext}").write_bytes(data)
            try:
                docs = ingest_corpora(tmp, C.CORPORA)  # redaction happens inside ingest (_finalize)
            except Exception as e:  # noqa: BLE001  corrupt PDF/DOCX etc.: type only, never content
                skipped.append((safe, f"could not parse ({type(e).__name__})"))
                continue
            texts = [d.text for d in docs if d.text.strip()]
            if not texts:
                skipped.append((safe, "no extractable text"))
                continue
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(safe).stem)[:60] or "upload"
            digest = hashlib.sha256(("\n\n".join(texts)).encode()).hexdigest()[:8]
            (dest / f"{stem}-{digest}.md").write_text("\n\n".join(texts), encoding="utf-8")
            saved.append(safe)
            n_docs += len(texts)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return {"saved": saved, "skipped": skipped, "docs": n_docs}


def clear_uploads(dest: str | Path) -> None:
    shutil.rmtree(dest, ignore_errors=True)
