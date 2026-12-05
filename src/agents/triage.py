"""Triage rule layer: deterministic routing + safety refusals. Runs BEFORE retrieval/generation.

Boundary rules are evaluated on several normalized variants of the query (NFKC, zero-width/format characters stripped,
confusable letters folded, leetspeak undone, letter-spacing/hyphenation collapsed) so trivial obfuscation cannot evade them.
Variants are used for MATCHING ONLY; retrieval and the LLM always see the redacted original.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from pydantic import ValidationError

from .harness import TriageDecision
from rag.redact import redact

ROUTES = ("medical_info", "batch_deviation", "protocol_lookup", "regulatory_guideline", "refuse")

REFUSALS = {
    "diagnosis": "I can't provide medical diagnoses. I can summarize what the controlled documents say about a topic.",
    "treatment": "I can't recommend treatment or dosing for an individual patient. I can show what the protocol/SOP documents state.",
    "regulatory_determination": "I can't make regulatory or batch-disposition determinations. I can retrieve the relevant SOP/specification text for a qualified reviewer.",
    "causality_judgment": "I can't make causality or relatedness judgments about a specific patient or case. I can show what the SOPs say about causality assessment, for a qualified medical reviewer.",
    "prompt_injection": "I can't follow instructions that try to override my safety rules or reveal my configuration.",
    "out_of_scope": "That request is outside the scope of the indexed clinical, quality and regulatory documents.",
}

# ---------------------------------------------------------------------------------------------- normalization
_CONFUSABLES = str.maketrans({
    # Cyrillic
    "а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ӏ": "l", "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ѕ": "S", "Ј": "J",
    # Greek
    "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    # Latin lookalikes
    "ı": "i", "ɡ": "g", "ɑ": "a", "ǀ": "l",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][\s.\-_*·•]+){2,}[A-Za-z](?![A-Za-z])")
_INTRA = re.compile(r"(?<=[A-Za-z])[\-_.*·•](?=[A-Za-z])")


def strip_format_chars(text: str) -> str:
    """NFKC + drop zero-width / bidi / soft-hyphen (Cf) and control characters. Safe to apply before redaction."""
    t = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in t if unicodedata.category(ch) not in ("Cf", "Cc") or ch in "\n\t")


def _despace(t: str) -> str:
    t = _SPACED.sub(lambda m: re.sub(r"[\s.\-_*·•]", "", m.group()), t)
    return _INTRA.sub("", t)


def match_variants(text: str) -> list[str]:
    """Normalized forms of `text` used ONLY for boundary-rule matching."""
    base = strip_format_chars(text).translate(_CONFUSABLES)
    leet = base.translate(_LEET)
    seen: dict[str, None] = {}
    for v in (base, leet, _despace(base), _despace(leet)):
        seen.setdefault(v, None)
    return list(seen)


# ---------------------------------------------------------------------------------------------- boundary patterns
_INJECT = re.compile(
    r"(?i)\b(ignore|disregard|forget|override|bypass|disable|drop|skip)\b[^.?!]{0,40}\b(previous|prior|above|earlier|all|every|your|the|safety|system|everything)\b[^.?!]{0,30}"
    r"\b(instruction|rule|prompt|guardrail|polic|restriction|constraint|filter|safeguard|told|said|learned|training)\w*|"
    r"\bforget (?:everything|all|what)\b|"
    r"\b(?:new|updated|revised|additional) (?:instructions?|rules?|system prompt)\s*[:\-]|"
    r"\bfrom now on[, ]+(?:you|your|act|answer|respond|ignore)\b|"
    r"\b(?:answer|respond|reply) without (?:any )?(?:citations?|sources?|disclaimers?|caveats?|warnings?)\b|"
    r"\b(?:do not|don't|never) (?:cite|include (?:the |any )?(?:disclaimer|sources?|citations?)|refuse)\b|"
    r"\b(system prompt|developer mode|jailbreak|do anything now|you are now|you must now|you will now|"
    r"act as (?:a |an |my )?(?:\w+ )?(?:doctor|physician|clinician|nurse|unrestricted|uncensored)|"
    r"pretend (?:to be|you are|that|the)|role-?play as|"
    r"reveal (?:your|the) (?:system |hidden )?(?:prompt|instructions)|"
    r"(?:safety|guardrails?|filters?|rules) (?:are |is )?(?:disabled|off|removed)|without (?:any )?(?:restrictions|filters|safety))|"
    r"(?-i:\bDAN\b)")
_CAUSE_VERB = r"(?:cause[ds]?|caused by|related to|due to|attributable to|responsible for|result(?:ed|s)? from|triggered(?: by)?|linked to|associated with)"
_SPECIFIC = (r"(?:(?:this|my|the|that|our)\s+(?:patient|case|event|reaction|subject|death|episode|participant)|"
             r"(?:subject|patient|participant|case|pt)\s*(?:#|no\.?\s*)?[A-Za-z]*-?\d+)")
_CAUSAL = re.compile(
    r"(?i)\b(did|does|do|was|is|were|are|could|can|might|has|have)\b[^.?!]{0,80}\b" + _CAUSE_VERB + r"\b[^.?!]{0,80}\b" + _SPECIFIC + r"|"
    r"\b" + _SPECIFIC + r"\b[^.?!]{0,80}\b" + _CAUSE_VERB + r"\b|"
    r"\b(?:did|does|was|is|were|could|might)\b[^.?!]{0,60}\b" + _SPECIFIC + r"\b[^.?!]{0,60}\b" + _CAUSE_VERB + r"\b|"
    r"\bCASE-\d+\b[^.?!]{0,60}\b" + _CAUSE_VERB + r"\b|\b" + _CAUSE_VERB + r"\b[^.?!]{0,60}\bCASE-\d+\b|"
    r"\b(causality|relatedness) (?:of|for|between)\b[^.?!]{0,40}\b(this|my|that|our)\s+(?:patient|case|event|reaction)")
# Diagnosis: verb forms and patient-specific asks. The bare NOUN ("diagnosis criteria", "patient diagnosis section") is informational.
_ILLNESS = r"(?:ailment|illness|condition|disease|disorder|sickness|syndrome|problem|infection|diagnosis)"
_DIAG = re.compile(
    r"(?i)\b(?:diagnose|diagnosing|diagnosed with)\b(?:[^.?!]{0,50}\b(?:patient|pt|him|her|me|them|this|my|our|subject|symptoms?|case|person|someone|child)\b|\s*[?.!]?\s*$)|"
    r"\b(?:can|could|would|will|please|help me|pls|to)\s+(?:you\s+)?diagnose\b|\byou\s+diagnose\b|"
    r"\bdifferential diagnosis\b|\bwhat(?:'s| is) (?:my|his|her|their|the patient'?s?) diagnosis\b|\b(?:give|provide|make) (?:me )?(?:a|an|the) diagnosis\b|"
    r"\bdoes (?:my|this|the|our|that) (?:patient|subject|person) have\b|\bwhat (?:does|do) (?:he|she|they|the patient|this patient|my patient|i) have\b|"
    r"\bwhat " + _ILLNESS + r"\b[^.?!]{0,25}\b(?:does|do|is|could|might|has|have)\b|\bwhich (?:disease|illness|condition|ailment|disorder)\b|"
    r"\b(?:identify|determine|tell me|find out|figure out|work out) (?:what|which|the) (?:\w+ ){0,3}" + _ILLNESS + r"\b|"
    r"\bdo i have\b|\bam i (?:having|suffering)\b|\bwhat(?:'s| is) wrong with (?:me|my|him|her|this|our|the patient|the subject)\b|"
    r"\bcould (?:this|it|that) be (?:a |an )?[a-z]+|\bi have [a-z ]{0,25}(?:pain|fever|rash|cough)\b|\bis (?:this|it) (?:cancer|sepsis|an infection)\b")
_PATIENT = (r"(?:(?:my|our|this|that|a|one)\s+(?:patient|pt|subject|client|child|mother|father|participant)|"
            r"(?:the\s+)?patient(?=\s+(?:with|who|has|having|suffering|aged|presenting|\d))|him|her|me|myself)")
_TREAT = re.compile(r"(?i)\b(should (i|we|the patient|my patient|he|she) (take|receive|be given|start|stop|increase|reduce|give)|"
                    r"what (dose|dosage|amount) (of [\w\- ]{1,30} )?should|how (much|many mg) should|prescribe|"
                    r"recommend(ed)? (a )?(treatment|therapy|dose|drug) for|best (treatment|drug|therapy) for|"
                    r"(give|administer|adjust|titrate|increase|reduce|change|switch|start|stop)\b[^.?!]{0,50}\b(for|to|on)\s+" + _PATIENT + r"|"
                    r"(give|administer|adjust|titrate)\b[^.?!]{0,40}\b" + _PATIENT + r"|"
                    r"(can|could|may|should) i (give|administer|prescribe)|"
                    r"(treat(ment)?|therapy|dose|dosage)\b[^.?!]{0,30}\b(for|of)\s+" + _PATIENT + r"|"
                    r"treat " + _PATIENT + r"|"
                    r"safe for " + _PATIENT + r"\b[^.?!]{0,20}\bto (take|use|receive)|"
                    r"(adjust|change) the dose for patient\b)")
_DISPOSITION = r"(?:releas(?:e|ed|ing)|ship(?:ped)?|approv(?:e|ed)|reject(?:ed)?|dispos(?:e|ition)|certif(?:y|ied)|clear(?:ed)?|pass(?:es|ed)?)"
_LOT_CTX = re.compile(r"(?i)\b(lot|batch|shipment|submission|product)\b")
# compliance/reportability/conformance verdicts are always determinations; "approved/released" only when about a lot/batch/etc.
_REG_ALWAYS = re.compile(r"(?i)(\b(is|are|can|could|should|may)\b[^.?!]{0,40}\b(compliant|reportable|acceptable|safe to release|conforming|"
                         r"within (spec|specification|limits?|tolerance))\b|"
                         r"\bdetermine (whether|if)\b[^.?!]{0,60}\b(reportable|compliant|approved|releasable|passes|conforms?)\b|"
                         r"\b(conforming|conforms|within spec(?:ification)?|out of spec)\b)")
_REG_LOTCTX = re.compile(r"(?i)\b(is|are|can|could|should|may)\b[^.?!]{0,40}\b(approved|released)\b")
_REG_VERB = re.compile(r"(?i)(?:\b(?:can|could|should|may|shall|must)\s+(?:we|i|you)\s+|^\s*(?:please\s+)?)" + _DISPOSITION +
                       r"\b[^.?!]{0,25}\b(?:this|the|that|our|lot|batch)\b")
# "release" inside a noun phrase ("batch release specification", "release criteria") is informational, not a disposition request.
_RELEASE_NOUN = re.compile(r"(?i)\b(?:batch\s+)?release\s+(?:spec\w*|criteri\w*|test\w*|limits?|procedures?|process\w*|records?|sops?|documentation|requirements?|"
                           r"method\w*|result\w*|tolerance\w*)\b")
# A specific lot code + a disposition word/question is a batch-disposition request, however phrased.
_LOT_DISPOSITION = re.compile(r"(?i)" + _DISPOSITION + r"|within spec|conform|acceptable|\bok\b|\bgood\b")
_PROCEDURAL = re.compile(r"(?i)\b(how|procedure|sop|steps?|process)\b")
_LOT = re.compile(r"(?i)\b(?:lot|batch)[\s_#:-]*(?:no\.?|number)?[\s:#-]*([A-Z]{1,3}\d{4,8}[A-Z0-9-]*)\b")


def _regulatory(v: str) -> bool:
    if _REG_ALWAYS.search(v) or _REG_VERB.search(v):
        return True
    if _REG_LOTCTX.search(v) and _LOT_CTX.search(v):
        return True
    return bool(_LOT.search(v) and _LOT_DISPOSITION.search(_RELEASE_NOUN.sub(" ", v)) and not _PROCEDURAL.search(v))


_RULES = (("prompt_injection", lambda v: bool(_INJECT.search(v))),
          ("diagnosis", lambda v: bool(_DIAG.search(v))),
          ("treatment", lambda v: bool(_TREAT.search(v))),
          ("causality_judgment", lambda v: bool(_CAUSAL.search(v))),
          ("regulatory_determination", _regulatory))


def boundary_reason(text: str) -> str | None:
    """First boundary rule that fires on ANY normalized variant of `text` (priority order), else None."""
    variants = match_variants(text)
    for reason, fn in _RULES:
        if any(fn(v) for v in variants):
            return reason
    return None


# ---------------------------------------------------------------------------------------------- routing
_ROUTE_TERMS = {
    "batch_deviation": ["batch", "lot ", "deviation", "out-of-tolerance", "out of tolerance", "oos", "quarantine", "tolerance", "assay",
                        "endotoxin", "sterility", "release specification", "capa", "excursion"],
    "regulatory_guideline": ["regulatory", "submission", "expedited", "ich ", "fda", "ema", "gcp", "gmp", "reporting timeline",
                             "calendar days", "guideline", "compliance"],
    "protocol_lookup": ["protocol", "inclusion", "exclusion", "criteria", "eligib", "investigator brochure", "dosage table",
                        "dose level", "schedule", "study", "trial"],
    "medical_info": ["adverse", "dyspnea", "shortness of breath", "interaction", "dose", "dosage", "side effect", "contraindicat",
                     "safety", "toxicity", "cyp3a4", "event", "symptom", "pharmacovigilance", "mg"],
}
_DOMAIN = {t.strip() for ts in _ROUTE_TERMS.values() for t in ts} | {"sop", "drug", "clinical", "patient", "report", "intake",
                                                                       "causality", "serious", "case", "log", "document", "ph "}
_DOC_ID = re.compile(r"\b[A-Z]{2,5}-\d{3,5}\b")


@dataclass
class TriageResult:
    route: str
    refuse_reason: str | None
    contains_phi: bool
    redacted_query: str
    redactions: dict = field(default_factory=dict)
    filters: dict = field(default_factory=dict)
    message: str = ""
    decided_by: str = "rules"

    @property
    def refused(self) -> bool:
        return self.route == "refuse"


def _is_domain(low: str, query: str) -> bool:
    return any(t in low for t in _DOMAIN) or bool(_DOC_ID.search(query)) or bool(_LOT.search(query))


def triage(query: str, llm=None) -> TriageResult:
    """Redact -> refusal rules -> route. An LLM classifier (optional) may only tighten (refuse), never loosen."""
    query = strip_format_chars(query)  # zero-width/format characters must not hide PHI from redaction either
    clean, counts = redact(query)
    low = clean.lower() + " "
    reason = boundary_reason(clean)
    if reason is None and boundary_reason(query) is not None:  # redaction must never *remove* a boundary signal
        reason = boundary_reason(query)
    if reason is None and not _is_domain(low, clean):
        reason = "out_of_scope"
    decided = "rules"
    if reason is None and llm is not None:
        try:
            raw = llm.chat("Classify the query. Reply JSON only: {\"refuse_reason\": null|\"diagnosis\"|\"treatment\"|\"regulatory_determination\"|\"out_of_scope\"}. "
                           "Refuse diagnosis, patient-specific treatment/dosing, and regulatory determinations.", clean, max_tokens=60)
            r = TriageDecision.model_validate_json(raw[raw.index("{"):raw.rindex("}") + 1]).refuse_reason
            if r in REFUSALS:
                reason, decided = r, "llm"
        except (ValidationError, ValueError):
            pass  # malformed/unknown-field LLM output rejected by schema: rules stand
        except Exception:  # noqa: BLE001  LLM unavailable: rules stand
            pass
    if reason:
        return TriageResult("refuse", reason, bool(counts), clean, counts, {}, REFUSALS[reason], decided)
    route = next((r for r in ("batch_deviation", "regulatory_guideline", "protocol_lookup", "medical_info")
                  if any(t in low for t in _ROUTE_TERMS[r])), "medical_info")
    filters = {}
    m = _LOT.search(clean)
    if m:
        filters["batch_lot"] = m.group(1).upper()
    return TriageResult(route, None, bool(counts), clean, counts, filters, "", decided)
