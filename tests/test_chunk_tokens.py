import pytest

from rag import config as C
from rag.stage1_ingest import ingest_corpora
from rag.stage2_chunk import chunk_documents, parse_blocks
from rag.stage3_tokens import build_representations, exact_tokens, get_tokenizer, lexical_tokens


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer(C.TOK_CL100K)


@pytest.fixture(scope="module")
def docs(corpus):
    return ingest_corpora(corpus)


@pytest.mark.parametrize("choice", C.CHUNKERS)
def test_budget_and_dosage_table_intact(docs, tok, choice):
    chunks, stats = chunk_documents(docs, choice, tok, 512, 64)
    assert chunks and all(tok.count(c.text) <= 512 for c in chunks)
    assert [c for c in chunks if "Dose Level | Dose | Schedule" in c.text]
    onc = [c for c in chunks if c.doc_id.endswith("ONC-1042_protocol.pdf") and "Dose Level" in c.text][0]
    assert "3 | 300 mg | BID" in onc.text


@pytest.mark.parametrize("choice", C.CHUNKERS)
def test_criteria_block_not_split(docs, tok, choice):
    chunks, _ = chunk_documents(docs, choice, tok)
    c = [c for c in chunks if c.doc_id.endswith("ONC-1042_protocol.pdf") and "Exclusion Criteria" in c.text][0]
    assert "1. Prior exposure to Zelvotinib" in c.text and "2. Dyspnea at rest" in c.text
    assert "3. Concomitant strong CYP3A4" in c.text


def test_chunk_hash_deterministic_and_unique(docs, tok):
    a, _ = chunk_documents(docs, C.CHUNK_RECURSIVE, tok)
    b, _ = chunk_documents(docs, C.CHUNK_RECURSIVE, tok)
    assert [c.chunk_hash for c in a] == [c.chunk_hash for c in b]
    assert len({c.chunk_hash for c in a}) == len(a)


def test_oversize_table_split_by_rows_with_header(tok):
    rows = "\n".join(f"{i} | {i * 10} mg | QD" for i in range(400))
    from rag.stage1_ingest import Document
    d = Document("x.md", "Dosage and Administration\nDose Level | Dose | Schedule\n" + rows, "sop", "x.md", {})
    chunks, _ = chunk_documents([d], C.CHUNK_RECURSIVE, tok, 128)
    assert len(chunks) > 1
    assert all(tok.count(c.text) <= 128 and "Dose Level | Dose | Schedule" in c.text for c in chunks)


def test_fixed_chunker_splits_long_prose_with_overlap(tok):
    from rag.stage1_ingest import Document
    d = Document("p.md", " ".join(f"word{i}" for i in range(2000)), "sop", "p.md", {})
    chunks, _ = chunk_documents([d], C.CHUNK_FIXED, tok, 512, 64)
    assert len(chunks) >= 4 and all(tok.count(c.text) <= 512 for c in chunks)


def test_parse_blocks_marks_tables_atomic():
    bs = parse_blocks("Intro text\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nTail")
    assert any(b.is_table and b.atomic for b in bs)


def test_lexical_prep_synonyms_codes_negation():
    t = lexical_tokens("Shortness of breath, no response, Lot ZX20431 at 10 mg")
    assert "dyspnea" in t and "zx20431" in t and "no" in t and "the" not in lexical_tokens("the cat")
    assert "zx20431" in exact_tokens("Lot ZX20431")


@pytest.mark.parametrize("choice", [C.TOK_CL100K, C.TOK_O200K, C.TOK_PORTER])
def test_dual_representation_and_budget_accounting(docs, choice):
    t = get_tokenizer(choice)
    chunks, _ = chunk_documents(docs, C.CHUNK_RECURSIVE, t)
    reprs, stats = build_representations(chunks, t, 512)
    assert stats["over_budget"] == 0 and stats["chunks"] == len(chunks)
    r = reprs[chunks[0].chunk_hash]
    assert r.subword_ids and r.stems and r.token_count > 0


def test_budget_flag_when_exceeded(docs, tok):
    chunks, _ = chunk_documents(docs, C.CHUNK_RECURSIVE, tok)
    _, stats = build_representations(chunks, tok, 5)
    assert stats["over_budget"] > 0


@pytest.mark.parametrize("hdr", ["### 5.1 Inclusion Criteria", "5.2 Exclusion Criteria (Part A)", "Inclusion Criteria"])
def test_criteria_atomic_for_numbered_headings(tok, hdr):
    from rag.stage1_ingest import Document
    d = Document("c.md", f"{hdr}\n1. Age >= 18\n2. ECOG 0-1\n3. Adequate renal function\n\nNext paragraph here.", "sop", "c.md", {})
    chunks, _ = chunk_documents([d], C.CHUNK_RECURSIVE, tok)
    crit = [c for c in chunks if "Age >= 18" in c.text]
    assert len(crit) == 1 and "3. Adequate renal function" in crit[0].text and crit[0].atomic
