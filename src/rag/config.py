"""Pipeline configuration: one field per stage choice."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# Stage 1 corpora
CORPUS_PROTOCOLS = "Clinical Trial Protocols & Investigator Brochures (PDF/DOCX)"
CORPUS_SOPS = "Pharmacovigilance & Quality SOP Vault (Markdown/Obsidian)"
CORPUS_LOGS = "Structured Batch Deviation & Safety Logs (JSON/CSV)"
CORPORA = [CORPUS_PROTOCOLS, CORPUS_SOPS, CORPUS_LOGS]

# Stage 2
CHUNK_FIXED = "Fixed-Size (512 tokens, 64-token overlap)"
CHUNK_RECURSIVE = "Recursive Section / Clinical Header Split"
CHUNK_SEMANTIC = "Semantic Similarity Breakpoint Splitting"
CHUNKERS = [CHUNK_FIXED, CHUNK_RECURSIVE, CHUNK_SEMANTIC]

# Stage 3
TOK_CL100K = "tiktoken cl100k_base"
TOK_O200K = "tiktoken o200k_base"
TOK_BGE = "HuggingFace Subword (BAAI/bge-large-en-v1.5)"
TOK_QWEN = "HuggingFace Subword (Qwen/Qwen2.5-0.5B)"
TOK_PORTER = "Biomedical Porter Stemmer + Stopword Filtering"
TOKENIZERS = [TOK_CL100K, TOK_O200K, TOK_BGE, TOK_QWEN, TOK_PORTER]

# Stage 4
EMB_OPENROUTER = "OpenRouter API (text-embedding-3-small)"
EMB_BGE = "Local Dense Bi-Encoder (BAAI/bge-large-en-v1.5)"
EMB_HYBRID = "Hybrid Sparse + Dense (BM25 + BGE)"
EMBEDDERS = [EMB_OPENROUTER, EMB_BGE, EMB_HYBRID]

# Stage 5
IDX_FLAT = "Flat Exact Search (IndexFlatIP)"
IDX_HNSW = "HNSW Graph Index (M=16, efConstruction=200)"
IDX_RRF = "Hybrid RRF (BM25 + HNSW, k=60)"
INDEXES = [IDX_FLAT, IDX_HNSW, IDX_RRF]

# Stage 6
STORE_FAISS = "FAISS (local serialized index + SQLite metadata)"
STORE_CHROMA = "ChromaDB (persistent local collection)"
STORE_QDRANT = "Qdrant (local disk with payload filters)"
STORES = [STORE_FAISS, STORE_CHROMA, STORE_QDRANT]

HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
RRF_K = 60
CHUNK_TOKENS = 512
CHUNK_OVERLAP = 64
OVERLAP_MIN_RATIO = 0.10  # invariant: chunk overlap must be 10%-15% of the token budget
OVERLAP_MAX_RATIO = 0.15
ABSTAIN_THRESHOLD = 0.40  # deterministic abstention: dense cosine similarity below this => no answer
EXACT_CODE_BM25_MIN = 2.0  # exception: strong lexical match on a rare code (lot / protocol id)
MAX_ITERATIONS = 5  # ReAct loop bound
CIRCUIT_BREAKER_FAILURES = 2  # identical tool failures before the breaker trips


def overlap_for(budget: int) -> int:
    """Overlap tokens for a budget, inside the 10%-15% invariant (12.5% target)."""
    return max(1, round(budget * 0.125))


def check_overlap(budget: int, overlap: int) -> None:
    r = overlap / budget
    if not (OVERLAP_MIN_RATIO - 1e-9 <= r <= OVERLAP_MAX_RATIO + 1e-9):
        raise ValueError(f"chunk overlap {overlap}/{budget} = {r:.1%} violates the 10%-15% invariant")


@dataclass
class PipelineConfig:
    corpora: list[str] = field(default_factory=lambda: list(CORPORA))
    chunker: str = CHUNK_RECURSIVE
    tokenizer: str = TOK_CL100K
    embedder: str = EMB_BGE
    index: str = IDX_HNSW
    store: str = STORE_FAISS
    ef_search: int = 64
    top_k: int = 5
    token_budget: int = CHUNK_TOKENS
    offline_ok: bool = True  # allow graceful fallback if a model/backend is unavailable

    def hash(self) -> str:
        """Stable short hash for the audit trail (never includes secrets)."""
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]
