"""Stage 2: chunking. Tables and inclusion/exclusion criteria are atomic; chunk_hash is deterministic."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .fallbacks import hash_embed
from .stage3_tokens import Tokenizer

CLINICAL_HEADERS = re.compile(
    r"(?i)^(?:#{1,6}\s+.+|\d+(?:\.\d+)*\.?\s+[A-Z].{2,60}|"
    r"(?:inclusion criteria|exclusion criteria|dosage(?: and administration)?|dose modification|safety reporting|"
    r"purpose|scope|procedure|timelines|submission|deviations?|batch release specification|known interactions|"
    r"dosage table|adverse events?|contraindications|warnings(?: and precautions)?|storage)\s*:?)$")
_CRITERIA = re.compile(r"(?i)^(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*\.?\s+)?(?:inclusion|exclusion)\s+criteria")


@dataclass
class Chunk:
    chunk_hash: str
    doc_id: str
    text: str
    section: str
    metadata: dict = field(default_factory=dict)
    atomic: bool = False  # contains an intact table / criteria block


def chunk_hash(doc_id: str, text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256((doc_id + "\0" + norm).encode("utf-8")).hexdigest()


@dataclass
class Block:
    text: str
    section: str
    atomic: bool = False
    is_table: bool = False
    heading: bool = False  # block is only a section heading line


def _is_table_line(l: str) -> bool:
    return l.count("|") >= 2


def parse_blocks(text: str) -> list[Block]:
    """Split a doc into section-tagged blocks: tables and criteria sections are atomic."""
    blocks: list[Block] = []
    section = ""
    para: list[str] = []
    table: list[str] = []
    crit: list[str] | None = None
    para_heading = False

    def flush_para():
        nonlocal para_heading
        if para:
            blocks.append(Block("\n".join(para).strip(), section, heading=para_heading and len(para) == 1))
            para.clear()
        para_heading = False

    def flush_table():
        if table:
            blocks.append(Block("\n".join(table), section, True, True))
            table.clear()

    def flush_crit():
        nonlocal crit
        if crit:
            blocks.append(Block("\n".join(crit).strip(), section, True))
        crit = None

    for line in text.splitlines():
        s = line.strip()
        if not s:
            flush_para(); flush_table()
            if crit is not None:
                crit.append("")
            continue
        is_header = bool(CLINICAL_HEADERS.match(s)) and len(s) < 80
        if is_header and crit is not None and s[0].isdigit():
            is_header = False  # numbered list items inside a criteria block are content, not headings
        if is_header:
            flush_para(); flush_table(); flush_crit()
            section = s.lstrip("# ").rstrip(":")
            if _CRITERIA.match(s):
                crit = [s]
            else:
                para.append(s)
                para_heading = len(para) == 1
            continue
        if crit is not None:
            crit.append(s)
        elif _is_table_line(s):
            flush_para(); table.append(s)
        else:
            flush_table(); para.append(s)
    flush_para(); flush_table(); flush_crit()
    return [b for b in blocks if b.text]


def _split_table(b: Block, tok: Tokenizer, budget: int) -> list[Block]:
    """Over-budget table: split by rows, repeating the header row so each part is self-describing."""
    rows = b.text.splitlines()
    title = [b.section] if b.section else []  # repeat the section heading so each part is self-describing
    header = title + rows[:1] + ([rows[1]] if len(rows) > 1 and set(rows[1].replace("|", "").strip()) <= set("-: ") else [])
    body = rows[len(header) - len(title):]
    parts, cur = [], []
    for r in body:
        if cur and tok.count("\n".join(header + cur + [r])) > budget:
            parts.append(Block("\n".join(header + cur), b.section, True, True)); cur = []
        cur.append(r)
    if cur:
        parts.append(Block("\n".join(header + cur), b.section, True, True))
    return parts


def _split_by_tokens(text: str, tok: Tokenizer, budget: int, overlap: int) -> list[str]:
    ids = tok.encode(text)
    step = max(1, budget - overlap)
    out = []
    for i in range(0, len(ids), step):
        out.append(tok.decode(ids[i:i + budget]))
        if i + budget >= len(ids):
            break
    return out


def _normalize_blocks(blocks: list[Block], tok: Tokenizer, budget: int, overlap: int) -> list[Block]:
    """Guarantee every block fits the budget without breaking tables mid-row."""
    out: list[Block] = []
    for b in blocks:
        if tok.count(b.text) <= budget:
            out.append(b)
        elif b.is_table:
            if out and out[-1].heading and out[-1].section == b.section:
                out.pop()  # heading is re-attached to every table part
            out.extend(_split_table(b, tok, budget))
        elif b.atomic:  # long criteria list: split on list items
            cur: list[str] = []
            for ln in b.text.splitlines():
                if cur and tok.count("\n".join(cur + [ln])) > budget:
                    out.append(Block("\n".join(cur), b.section, True)); cur = [b.text.splitlines()[0]]
                cur.append(ln)
            if cur:
                out.append(Block("\n".join(cur), b.section, True))
        else:
            for piece in _split_by_tokens(b.text, tok, budget, overlap):
                out.append(Block(piece, b.section))
    return out


def _pack(blocks: list[Block], tok: Tokenizer, budget: int, overlap: int = 0, by_section: bool = False) -> list[tuple[str, str, bool]]:
    """Greedy pack blocks into chunks <= budget; optional tail overlap (<= overlap tokens)."""
    chunks: list[tuple[str, str, bool]] = []
    cur: list[Block] = []

    def emit():
        if cur:
            chunks.append(("\n".join(b.text for b in cur), cur[0].section, any(b.atomic for b in cur)))

    for b in blocks:
        if cur and (by_section and b.section != cur[-1].section or
                    tok.count("\n".join(x.text for x in cur + [b])) > budget):
            emit()
            tail: list[Block] = []
            if overlap and not by_section:
                for x in reversed(cur):
                    if tok.count("\n".join(y.text for y in [x] + tail)) <= overlap and not x.atomic:
                        tail.insert(0, x)
                    else:
                        break
            cur = tail
        cur.append(b)
    emit()
    return chunks


def _semantic_groups(blocks: list[Block], tok: Tokenizer, budget: int, embed_fn, percentile: float = 80.0):
    if len(blocks) < 2:
        return _pack(blocks, tok, budget)
    vecs = embed_fn([b.text for b in blocks])
    dist = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)
    cut = float(np.percentile(dist, percentile))
    chunks, cur = [], [blocks[0]]
    for i, b in enumerate(blocks[1:]):
        over = tok.count("\n".join(x.text for x in cur + [b])) > budget
        if dist[i] > cut or over:
            chunks.append(cur); cur = []
        cur.append(b)
    chunks.append(cur)
    return [("\n".join(b.text for b in g), g[0].section, any(b.atomic for b in g)) for g in chunks]


def chunk_documents(docs, choice: str, tok: Tokenizer, budget: int = C.CHUNK_TOKENS,
                    overlap: int | None = None, embed_fn=hash_embed) -> tuple[list[Chunk], dict]:
    overlap = C.overlap_for(budget) if overlap is None else overlap
    C.check_overlap(budget, overlap)
    seen: set[str] = set()
    chunks: list[Chunk] = []
    for d in docs:
        if d.doc_type == "log":  # one record = one atomic unit unless oversized
            blocks = [Block(d.text, "record", True)]
        else:
            blocks = parse_blocks(d.text)
        blocks = _normalize_blocks(blocks, tok, budget, overlap)
        if choice == C.CHUNK_FIXED:
            parts = _pack(blocks, tok, budget, overlap)
        elif choice == C.CHUNK_SEMANTIC:
            parts = _semantic_groups(blocks, tok, budget, embed_fn)
        else:
            parts = _pack(blocks, tok, budget, by_section=True)
        for text, section, atomic in parts:
            h = chunk_hash(d.doc_id, text)
            if h in seen:
                continue
            seen.add(h)
            md = dict(d.metadata); md["section"] = section
            chunks.append(Chunk(h, d.doc_id, text, section, md, atomic))
    stats = {"chunker": choice, "chunks": len(chunks), "atomic_chunks": sum(c.atomic for c in chunks),
             "docs": len(docs)}
    return chunks, stats
