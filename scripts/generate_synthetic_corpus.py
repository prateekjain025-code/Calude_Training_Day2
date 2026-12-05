#!/usr/bin/env python3
"""Generate a fully synthetic healthcare corpus (no real data) under data/synthetic."""
import csv
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "synthetic"

PROTOCOLS = [
    ("ONC-1042", "oncology", "Tumor response in advanced carcinoma", "Zelvotinib",
     [("Dose Level", "Dose", "Schedule"), ("1", "100 mg", "QD"), ("2", "200 mg", "QD"), ("3", "300 mg", "BID")]),
    ("CAR-2210", "cardiology", "Heart failure with reduced ejection fraction", "Cardiloprin",
     [("Dose Level", "Dose", "Schedule"), ("1", "5 mg", "QD"), ("2", "10 mg", "QD")]),
    ("NEU-3307", "neurology", "Early Alzheimer disease cognition", "Neurovex",
     [("Dose Level", "Dose", "Schedule"), ("1", "25 mg", "QD"), ("2", "50 mg", "QD")]),
]


def protocol_text(pid, area, title, drug, table):
    rows = "\n".join(" | ".join(r) for r in table)
    return [
        f"Protocol {pid}: {title}\nEffective Date: 2025-03-01\nTherapeutic area: {area}\nInvestigational product: {drug}",
        f"Inclusion Criteria\n1. Adults aged 18-75 with confirmed diagnosis relevant to {area}.\n"
        f"2. ECOG performance status 0-1.\n3. Adequate hepatic and renal function.\n\n"
        f"Exclusion Criteria\n1. Prior exposure to {drug}.\n2. Dyspnea at rest or uncontrolled pulmonary disease.\n"
        f"3. Concomitant strong CYP3A4 inhibitors (drug-drug interaction risk).\nSubject name: John Carter reported MRN: 88412907 at screening, phone 555-201-3344.",
        f"Dosage and Administration\n{rows}\nDose modification: reduce by one dose level for Grade 3 toxicity. "
        f"Shortness of breath (dyspnea) Grade >=2 requires interruption of {drug}.",
        "Safety Reporting\nAll serious adverse events must be reported within 24 hours of awareness. Contact safety@example.com.",
    ]


def make_pdf(path, pages):
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=letter)
    for i, body in enumerate(pages, 1):
        c.setFont("Helvetica", 9)
        c.drawString(72, 760, "ACME BIOPHARMA CONFIDENTIAL - Controlled Document")  # repeated header
        c.drawString(72, 30, f"Page {i} of {len(pages)}")
        c.setFont("Helvetica", 10)
        y = 720
        for line in body.split("\n"):
            c.drawString(72, y, line[:100])
            y -= 14
        c.showPage()
    c.save()


def make_docx(path, pid, title, drug, table):
    import docx
    d = docx.Document()
    d.add_heading(f"Investigator Brochure {pid}", 1)
    d.add_paragraph(f"{title}. Effective Date: 2025-06-15. Investigational product {drug}.")
    d.add_heading("Dosage Table", 2)
    t = d.add_table(rows=len(table), cols=len(table[0]))
    for i, r in enumerate(table):
        for j, v in enumerate(r):
            t.cell(i, j).text = v
    d.add_heading("Known Interactions", 2)
    d.add_paragraph(f"{drug} exposure increases with strong CYP3A4 inhibitors; avoid co-administration.")
    d.save(str(path))


SOPS = {
    "SOP-PV-001 Adverse Event Intake.md": """---
owner: Drug Safety
---
# SOP-PV-001 Adverse Event Intake
Effective Date: 2025-01-10
## Purpose
Define intake of adverse events (AE) including dyspnea (shortness of breath) for [[SOP-PV-002 Expedited Reporting]].
## Procedure
1. Record reporter details; redact patient identifiers.
2. Classify seriousness. Serious events are forwarded to case processing within 1 business day.
## Timelines
Fatal or life-threatening unexpected events: 7 calendar days. Other serious unexpected: 15 calendar days.
""",
    "SOP-PV-002 Expedited Reporting.md": """# SOP-PV-002 Expedited Reporting
Effective Date: 2025-02-20
## Scope
Applies to oncology and cardiology programs.
## Submission
Submit to regulatory authority via the safety gateway. Medical reviewer confirms causality assessment; this SOP does not make regulatory determinations.
""",
    "SOP-QA-014 Batch Release.md": """# SOP-QA-014 Batch Release
Effective Date: 2025-04-01
## Batch Release Specification
| Test | Limit |
|---|---|
| Assay | 95.0-105.0 % label claim |
| pH | 6.8-7.4 |
| Endotoxin | <= 0.5 EU/mg |
| Sterility | No growth |
## Deviations
Any out-of-tolerance result for Lot ZX20431 or similar triggers a deviation investigation per SOP-QA-020.
""",
}

DEVIATIONS = [
    {"id": "DEV-0001", "batch_lot": "ZX20431", "product": "Zelvotinib", "therapeutic_area": "oncology",
     "description": "Assay result 94.2% below 95.0% limit for Lot ZX20431.", "status": "open", "effective_date": "2025-05-02",
     "reporter": "Ms. Alice Brown, phone 555-310-7788"},
    {"id": "DEV-0002", "batch_lot": "CP33017", "product": "Cardiloprin", "therapeutic_area": "cardiology",
     "description": "Endotoxin 0.62 EU/mg above 0.5 EU/mg limit; batch quarantined.", "status": "closed", "effective_date": "2025-05-19"},
    {"id": "DEV-0003", "batch_lot": "NV90125", "product": "Neurovex", "therapeutic_area": "neurology",
     "description": "pH excursion 7.6 during hold; investigation ongoing.", "status": "open", "effective_date": "2025-06-01"},
]
SAFETY = [
    {"case_id": "CASE-100", "product": "Zelvotinib", "event": "Dyspnea Grade 2", "patient": "Patient: Robert Hale",
     "narrative": "Patient: Robert Hale DOB: 1961-04-12 MRN: 7731902 reported shortness of breath on Day 14; dose interrupted.",
     "therapeutic_area": "oncology", "effective_date": "2025-04-22"},
    {"case_id": "CASE-101", "product": "Cardiloprin", "event": "Hypotension Grade 1", "patient": "",
     "narrative": "Transient hypotension resolved without intervention.", "therapeutic_area": "cardiology",
     "effective_date": "2025-05-03"},
]


def main():
    (OUT / "protocols").mkdir(parents=True, exist_ok=True)
    (OUT / "sops").mkdir(exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    for pid, area, title, drug, table in PROTOCOLS:
        make_pdf(OUT / "protocols" / f"{pid}_protocol.pdf", protocol_text(pid, area, title, drug, table))
    make_docx(OUT / "protocols" / "ONC-1042_IB.docx", *[PROTOCOLS[0][k] for k in (0, 2, 3, 4)])
    for name, body in SOPS.items():
        (OUT / "sops" / name).write_text(body, encoding="utf-8")
    (OUT / "logs" / "batch_deviations.json").write_text(json.dumps(DEVIATIONS, indent=2), encoding="utf-8")
    with (OUT / "logs" / "safety_cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(SAFETY[0]))
        w.writeheader()
        w.writerows(SAFETY)
    print(f"Synthetic corpus written to {OUT}")


if __name__ == "__main__":
    main()
