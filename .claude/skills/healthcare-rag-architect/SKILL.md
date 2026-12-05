---
name: healthcare-rag-architect
description: Use when building or modifying any of the 6 RAG stages (ingestion, chunking, tokenization, embedding, indexing, vector store) in src/rag/ or PipelineConfig. Enforces overlap, table integrity, L2 normalization and abstention invariants.
---

# Healthcare RAG Architect

Scope: strictly informational SOP/protocol synthesis. Never diagnosis, treatment recommendation, or regulatory determination.

## Invariants (check every stage change against these)
1. **Chunk overlap 10%-15% of the token budget.** `config.overlap_for(budget)` (12.5%) and `config.check_overlap()`; `chunk_documents` raises on violation. Never hardcode an overlap without the check.
2. **Table / protocol integrity.** Dosage tables, batch tolerance tables and Inclusion/Exclusion criteria blocks are atomic (`stage2_chunk.parse_blocks`). Over-budget tables split by row with the section heading + header row repeated; never mid-row. Numbered list items inside a criteria block are content, not headings.
3. **L2 normalization.** Every dense vector is L2-normalized (`fallbacks.l2_normalize`) before cache, index or store, so inner product == cosine. Add a unit-norm test for any new embedder.
4. **Deterministic abstention.** If the top dense cosine similarity is `< config.ABSTAIN_THRESHOLD` (0.40) the answer is `INSUFFICIENT` with no citations and no LLM call (`answer.sufficient`). Only exception: a rare-code lexical match with BM25 score >= `EXACT_CODE_BM25_MIN`. Never lower the threshold to make a test pass; fix the fixture.
5. **Determinism.** `chunk_hash = sha256(doc_id + "\0" + normalized text)`; single-threaded HNSW build; ties broken by `chunk_hash`; embeddings cached by `(model, chunk_hash)`.
6. **PHI before chunking.** Redaction (`redact.py`) runs in Stage 1, before chunking/embedding. Redact structured metadata and doc ids too.
7. **Atomic rebuild.** Build in a staging dir, swap by rename; keep the old store open until the swap succeeds.

## Workflow
Edit stage module -> add a pytest per option plus one negative test -> `.venv/bin/pytest -q` -> `.venv/bin/ruff check .` -> expose stats in the Inspector tab.
