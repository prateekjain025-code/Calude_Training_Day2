from rag import config as C
from rag.redact import contains_phi, redact
from rag.stage1_ingest import extract_metadata, ingest_corpora, strip_boilerplate


def test_redacts_all_phi_types():
    t = "Patient: John Carter MRN: 88412907 SSN 123-45-6789 DOB: 1961-04-12 call 555-201-3344 mail jc@acme.org"
    out, counts = redact(t)
    for secret in ("John Carter", "88412907", "123-45-6789", "1961-04-12", "555-201-3344", "jc@acme.org"):
        assert secret not in out
    assert {"MRN", "SSN", "EMAIL", "PHONE", "DOB", "PATIENT_NAME"} <= set(counts)


def test_redaction_idempotent_and_no_false_positive_on_plain_text():
    out, _ = redact("Does my patient have heart failure?")
    assert out == "Does my patient have heart failure?"
    once, _ = redact("MRN: 1234567")
    assert redact(once)[0] == once


def test_negative_clean_text_has_no_phi():
    assert not contains_phi("Endotoxin limit is 0.5 EU/mg for lot ZX20431")


def test_strip_boilerplate_removes_repeated_headers_and_watermarks():
    pages = ["ACME CONFIDENTIAL\nbody one\nPage 1 of 2", "ACME CONFIDENTIAL\nbody two\nPage 2 of 2"]
    out = strip_boilerplate(pages)
    assert "ACME CONFIDENTIAL" not in out and "Page 1" not in out and "body one" in out


def test_metadata_extraction():
    m = extract_metadata("Protocol ONC-1042 oncology tumor. Effective Date: 2025-03-01. Lot ZX20431")
    assert m["protocol_id"] == "ONC-1042" and m["therapeutic_area"] == "oncology"
    assert m["effective_date"] == "2025-03-01" and m["batch_lot"] == "ZX20431"


def test_ingest_no_phi_survives_and_all_corpora(corpus):
    docs = ingest_corpora(corpus)
    assert {d.doc_type for d in docs} == {"protocol", "sop", "log"}
    assert all(not contains_phi(d.text) for d in docs)
    assert sum(sum(d.redactions.values()) for d in docs) > 0
    assert all("ACME BIOPHARMA CONFIDENTIAL" not in d.text for d in docs)


def test_corpus_selection_respected(corpus):
    docs = ingest_corpora(corpus, [C.CORPUS_SOPS])
    assert docs and {d.doc_type for d in docs} == {"sop"}


import pytest  # noqa: E402


@pytest.mark.parametrize("text,secret", [
    ("Patient Mary-Ann Smith reported", "Mary-Ann"), ("patient_name: john smith", "john smith"), ("Patient name - John Smith", "John Smith"),
    ("Patient: JOHN SMITH had dyspnea", "JOHN SMITH"), ("mr john smith called", "john"), ("SSN 123456789", "123456789"),
    ("ssn: 123 45 6789", "6789"), ("phone 5551234567", "5551234567"), ("+44 20 7946 0958", "7946"), ("MRN#A1", "A1"),
    ("DOB: March 3, 1975", "1975"), ("lives at 12 Main St", "Main St"), ("Boston MA 02115-1234", "02115"),
])
def test_extended_phi_patterns(text, secret):
    assert secret not in redact(text)[0]


def test_redaction_keeps_lot_codes_and_clinical_text():
    t = "Dr. reviewed lot ZX20431 at 10 mg; assay 95.0-105.0 %; what is the dose for the patient with dyspnea"
    assert redact(t)[0] == t


def test_log_metadata_and_doc_id_redacted_and_lot_normalized(tmp_path):
    import json
    (tmp_path / "l.json").write_text(json.dumps([{"id": "Patient name: John Smith", "therapeutic_area": "Patient name: John Smith",
                                                  "batch_lot": "ab12345-01", "description": "lot ab12345-01 deviation"}]))
    d = ingest_corpora(tmp_path)[0]
    assert "John Smith" not in d.doc_id and "John Smith" not in str(d.metadata)
    assert d.metadata["batch_lot"] == "AB12345"
