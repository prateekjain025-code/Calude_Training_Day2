"""Healthcare & Life Sciences RAG Workbench (Streamlit).

Run:  .venv/bin/streamlit run app.py
The OpenRouter API key lives ONLY in st.session_state (password input). It is never written to disk, logs, audit or telemetry.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from agents.code_review import run_full_audit  # noqa: E402
from agents.triage_agent import FAST_MODELS, GREETING_REPLY, Route, route_query  # noqa: E402
from rag import config as C  # noqa: E402
from rag.answer import DISCLAIMER, generate_answer  # noqa: E402
from rag.audit import AuditLog  # noqa: E402
from rag.hyde import generate_hypotheses, score_hypotheses  # noqa: E402
from rag.llm import DEFAULT_MODEL, SONNET_MODEL, SYNTHESIS_MODELS, TRIAGE_MODELS, OpenRouterClient, fetch_model_ids  # noqa: E402
from rag.pipeline import Pipeline  # noqa: E402
from rag.redact import redact  # noqa: E402
from rag.stage1_ingest import ingest_corpora  # noqa: E402
from rag.uploads import ALLOWED_EXT, clear_uploads, save_redacted_uploads  # noqa: E402
from rag.telemetry import Telemetry, summarize  # noqa: E402

# Runtime locations are overridable (tests point them at temp dirs). Nothing here ever stores the API key.
STATE_DIR = Path(os.environ.get("HEALTHRAG_STATE_DIR", ROOT / "state"))
LOGS_DIR = Path(os.environ.get("HEALTHRAG_LOGS_DIR", ROOT / "logs"))
DEV_AUDIT = LOGS_DIR / "claude_dev_audit.jsonl"
UPLOAD_DIR = STATE_DIR / "uploads"  # redacted text of UI uploads only (raw files are never kept)
audit = AuditLog(STATE_DIR / "audit.jsonl")
telemetry = Telemetry(LOGS_DIR / "openrouter_telemetry.jsonl")

ROUTE_BADGE = {Route.DIRECT_GREETING: "👋 DIRECT_GREETING", Route.RAG_PROTOCOL_LOOKUP: "📚 RAG_PROTOCOL_LOOKUP",
               Route.CLARIFICATION_NEEDED: "❓ CLARIFICATION_NEEDED", Route.CLINICAL_BOUNDARY_BLOCK: "🚫 CLINICAL_BOUNDARY_BLOCK"}
CONN_BADGE = {"ok": "🟢 Connected", "invalid_key": "🔴 Key rejected by OpenRouter", "rate_limited": "🟡 Rate limited (HTTP 429), retry shortly",
              "network_error": "🟠 Network error", "error": "🟠 Unexpected response"}

st.set_page_config(page_title="Healthcare RAG Workbench", page_icon="🧬", layout="wide")
st.title("🧬 Healthcare & Life Sciences RAG Workbench")
st.caption("Informational SOP/protocol synthesis only. Not for diagnosis, treatment, or regulatory determinations.")


def _fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]  # in-memory only; lets us detect "key changed" without keeping the key


def _model_picker(label: str, curated: list[str], default: str, key: str) -> str:
    live = st.session_state.get("model_ids", [])
    options = list(dict.fromkeys(curated + live)) + ["custom..."]
    pick = st.selectbox(label, options, index=options.index(default) if default in options else 0, key=f"pick_{key}")
    return st.text_input(f"Custom {label.lower()} id", "", key=f"custom_{key}").strip() if pick == "custom..." else pick


# ====================================================================================== sidebar: OpenRouter & pipeline control center
with st.sidebar:
    st.header("🔑 OpenRouter")
    api_key = st.text_input("OpenRouter API key (sk-or-v1-...)", type="password", key="openrouter_key",
                            help="Held in this browser session's memory only. Never written to disk, logs, audit or telemetry.")
    fp = _fingerprint(api_key) if api_key else None
    if not api_key:
        st.session_state.pop("conn", None)  # clearing the key clears every trace of connection state
    conn = st.session_state.get("conn")
    if conn and conn.get("fp") != fp:
        conn = None  # key changed: previous test result no longer applies
    if not api_key:
        st.error("⚪ No API key: all LLM calls are halted. Routing is rules-only; answers are extractive.")
    elif conn:
        (st.success if conn["status"] == "ok" else st.warning)(CONN_BADGE.get(conn["status"], "🟠 Unknown"))
        if conn["status"] == "ok" and conn.get("usage") is not None:
            st.caption(f"Account usage: ${conn['usage']:.4f}" + (f" of ${conn['limit']:.2f} limit" if conn.get("limit") else ""))
    else:
        st.info("🟡 Key entered, not tested yet")
    if st.button("Test connection", disabled=not api_key):
        res = OpenRouterClient(api_key, timeout=10.0, retries=1, telemetry=telemetry, purpose="test_connection").check_key()
        st.session_state["conn"] = {"fp": fp, "status": res["status"], "usage": res.get("usage"), "limit": res.get("limit")}
        st.rerun()
    llm_enabled = bool(api_key) and not (conn and conn["status"] == "invalid_key")

    st.subheader("Models (via OpenRouter)")
    triage_model = _model_picker("Triage model", list(dict.fromkeys(FAST_MODELS + TRIAGE_MODELS)), FAST_MODELS[0], "triage")
    synth_model = _model_picker("Synthesis generator model", SYNTHESIS_MODELS, DEFAULT_MODEL, "synth")
    if st.button("↻ Fetch live model list"):
        ids = fetch_model_ids()
        st.session_state["model_ids"] = ids
        st.toast(f"Loaded {len(ids)} models" if ids else "Could not reach OpenRouter; using the curated list")
        st.rerun()
    st.divider()

    st.header("⚙️ 6-Stage Pipeline")
    data_root = st.text_input("Data folder", str(ROOT / "data" / "synthetic"))
    if st.button("📥 Load synthetic healthcare corpus", help="Generates fake protocols (PDF/DOCX), SOP vault (Markdown), batch/safety logs (JSON/CSV)."):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_synthetic_corpus.py"), data_root], check=True, timeout=120)
        st.toast("Synthetic corpus written")
        st.rerun()
    corpora = st.multiselect("1 · Corpora", C.CORPORA, default=C.CORPORA)
    chunker = st.selectbox("2 · Chunking", C.CHUNKERS, index=1)
    tokenizer = st.selectbox("3 · Tokenization", C.TOKENIZERS)
    embedder = st.selectbox("4 · Embeddings", C.EMBEDDERS, index=1,
                            help="Local BGE downloads ~1.3GB on first use; falls back to an offline hash embedder if unavailable.")
    index = st.selectbox("5 · Index / Fusion", C.INDEXES, index=1)
    ef_search = st.slider("efSearch", 8, 512, 64, 8, disabled=index == C.IDX_FLAT)
    store = st.selectbox("6 · Vector DB", C.STORES)
    top_k = st.slider("Top-k", 1, 10, 5)
    st.subheader("Metadata filters")
    f_area = st.selectbox("Therapeutic area", ["", "oncology", "cardiology", "neurology", "immunology", "infectious disease", "diabetes", "general"])
    f_type = st.selectbox("Document type", ["", "protocol", "sop", "log"])
    f_lot = st.text_input("Batch lot", "")
    build_clicked = st.button("🔨 Build / Rebuild Index (atomic)", type="primary", width="stretch")

cfg = C.PipelineConfig(corpora=corpora, chunker=chunker, tokenizer=tokenizer, embedder=embedder, index=index,
                       store=store, ef_search=ef_search, top_k=top_k)
filters = {"therapeutic_area": f_area, "doc_type": f_type, "batch_lot": f_lot.strip().upper()}


# ====================================================================================== pipeline lifecycle
def _signature() -> tuple:
    return (cfg.chunker, cfg.tokenizer, cfg.embedder, cfg.index, cfg.store, tuple(cfg.corpora), fp, data_root)


def _get_pipeline() -> Pipeline:
    sig = _signature()
    pipe: Pipeline | None = st.session_state.get("pipe")
    if pipe is None or st.session_state.get("sig") != sig:
        if pipe is not None:
            pipe.close()  # drops the old Embedder (and any key it held)
        pipe = Pipeline(cfg, data_root, STATE_DIR, api_key=api_key or None, telemetry=telemetry)
        st.session_state.pop("load_error", None)
        try:
            pipe.load()
        except Exception as e:  # noqa: BLE001  collection built with a different embedder, etc.
            st.session_state["load_error"] = f"Could not load the saved collection ({type(e).__name__}). Rebuild it from the sidebar."
        st.session_state["pipe"], st.session_state["sig"] = pipe, sig
    pipe.cfg = cfg  # cheap knobs (top_k, ef_search) apply live
    return pipe


if not Path(data_root).exists():
    st.warning(f"Data folder not found: {data_root}. Use **Load synthetic healthcare corpus** in the sidebar.")
    st.stop()

pipe = _get_pipeline()
if build_clicked:
    with st.spinner("Ingesting → chunking → tokenizing → embedding → indexing → atomic swap..."):
        try:
            pipe.build(extra_roots=[UPLOAD_DIR])
            st.session_state.pop("load_error", None)
            st.success(f"Index rebuilt: {pipe.store.count()} chunks")
        except Exception as e:  # noqa: BLE001
            st.error(f"Build failed (live collection untouched): {type(e).__name__}. See Tab 3 for diagnostics.")
if st.session_state.get("load_error"):
    st.warning(st.session_state["load_error"])
if pipe.embedder.is_fallback:
    st.info(f"Embedding fallback active: {pipe.embedder.fallback_reason}. Offline hash embeddings are weak, so dense-only search may abstain "
            "(similarity < 0.40). Choose the **Hybrid RRF (BM25 + HNSW)** index, or a real embedder, for better recall.")

tab_chat, tab_xray, tab_review, tab_gov, tab_hyde = st.tabs(
    ["💬 1 · Triage & Grounded RAG Chat", "🔬 2 · Pipeline X-Ray", "🧪 3 · Code-Review & Debug Console", "📜 4 · Hooks & Governance Audit",
     "🧠 5 · HyDE Hypotheses"])


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


# ====================================================================================== TAB 1: chat
def _render_meta(meta: dict) -> None:
    c1, c2 = st.columns([2, 3])
    c1.markdown(f"**Route:** `{meta['route_badge']}` · decided by `{meta['decided_by']}`" + (f" (`{meta['model']}`)" if meta["model"] != "none" else ""))
    c2.markdown(meta["phi_status"])
    lat = meta["latency_ms"]
    m = st.columns(4)
    m[0].metric("Triage (ms)", lat["triage"])
    m[1].metric("Retrieval (ms)", lat["retrieval"])
    m[2].metric("Synthesis (ms)", lat["synthesis"])
    m[3].metric("Total (ms)", lat["total"])


with tab_chat:
    if not llm_enabled:
        st.warning("🛑 LLM calls are halted (no valid OpenRouter key). Triage uses deterministic rules and answers are extractive, "
                   "quoting retrieved documents only. Enter a key in the sidebar to enable the triage and synthesis models.")
    if pipe.store is None:
        st.info("No index yet. Choose options in the sidebar and click **Build / Rebuild Index**.")
    st.session_state.setdefault("history", [])
    for m in st.session_state["history"]:
        with st.chat_message(m["role"]):
            if m.get("meta"):
                _render_meta(m["meta"])
            st.markdown(m["content"])
            if m.get("sources"):
                st.caption("Source citations")
                st.dataframe([{k: v for k, v in s.items() if k != "text"} for s in m["sources"]], width="stretch", hide_index=True)
                for s in m["sources"]:
                    with st.expander(f"[{s['chunk']}] {s['protocol_or_sop_id']} · {s['section']}"):
                        st.text(s["text"])
    q = st.chat_input("Ask about protocols, SOPs, batch deviations, safety logs...")
    if q:
        t_all = time.perf_counter()
        router_llm = (OpenRouterClient(api_key, triage_model, timeout=20.0, retries=2, telemetry=telemetry, purpose="triage")
                      if llm_enabled and triage_model else None)
        synth_llm = (OpenRouterClient(api_key, synth_model, telemetry=telemetry, purpose="synthesis") if llm_enabled and synth_model else None)
        t0 = time.perf_counter()
        tri = route_query(q, router_llm)  # front door: PHI redaction + boundary rules + fast-model routing, BEFORE any retrieval
        lat = {"triage": _ms(t0), "retrieval": 0.0, "synthesis": 0.0}
        st.session_state["history"].append({"role": "user", "content": tri.redacted_query})
        sources, chunk_hashes, used_filters = [], [], dict(tri.filters)
        if tri.route is Route.CLINICAL_BOUNDARY_BLOCK:
            text, mode = f"🚫 {tri.message}\n\n_{DISCLAIMER}_", "refused"
        elif tri.route is Route.DIRECT_GREETING:
            text, mode = GREETING_REPLY, "greeting"
        elif tri.route is Route.CLARIFICATION_NEEDED:
            text, mode = f"❓ {tri.message}", "clarification"
        elif pipe.store is None:
            text, mode = "Build the index first (sidebar).", "none"
        else:
            try:
                sidebar = {k: v for k, v in filters.items() if v}
                f = {**tri.filters, **sidebar}  # explicit sidebar filters win over router-extracted ones
                t0 = time.perf_counter()
                hits = pipe.retrieve(tri.redacted_query, f)
                if not hits and tri.filters:  # router-extracted filters were only a hint: relax them (never the sidebar's)
                    f = dict(sidebar)
                    hits = pipe.retrieve(tri.redacted_query, f)
                lat["retrieval"] = _ms(t0)
                used_filters = f
                t0 = time.perf_counter()
                ans = generate_answer(tri.redacted_query, hits, synth_llm)
                lat["synthesis"] = _ms(t0)
                text, mode, chunk_hashes = ans.text, ans.mode, ans.citations
                cited = set(ans.citations)
                for h in hits:
                    if h.chunk_hash in cited:
                        dense = h.channels.get("dense", {}).get("score")
                        sources.append({"protocol_or_sop_id": h.metadata.get("protocol_id") or h.metadata.get("doc_id", ""),
                                        "doc": h.metadata.get("doc_id", ""), "section": h.metadata.get("section", ""),
                                        "similarity": None if dense is None else round(float(dense), 3),
                                        "fused_score": round(float(h.score), 4), "chunk": h.chunk_hash[:12], "text": h.text})
            except Exception as e:  # noqa: BLE001  surface the class only; never echo payloads
                text, mode = f"Retrieval error: {type(e).__name__}", "error"
        lat["total"] = _ms(t_all)
        phi_status = ("🛡️ PHI/PII detected and redacted before any processing: " + ", ".join(f"{k}×{v}" for k, v in sorted(tri.redactions.items()))
                      if tri.contains_phi else "🛡️ No PHI/PII detected")
        audit.record(query=tri.redacted_query, route=tri.route.value, refused=tri.blocked, refuse_reason=tri.block_reason,
                     contains_phi=tri.contains_phi, redactions=tri.redactions, config_hash=cfg.hash(), filters=used_filters,
                     chunk_hashes=chunk_hashes, model=synth_model if synth_llm and mode == "llm" else "none", answer_mode=mode, answer=text)
        st.session_state["history"].append({"role": "assistant", "content": text, "sources": sources, "meta": {
            "route_badge": ROUTE_BADGE[tri.route], "decided_by": tri.decided_by, "model": tri.model, "phi_status": phi_status, "latency_ms": lat}})
        st.rerun()

# ====================================================================================== TAB 2: pipeline X-Ray
with tab_xray:
    st.caption("Follow one document through the six stages under the current sidebar configuration. All text shown is PHI-redacted.")
    with st.expander("Per-stage build statistics & corpus files"):
        if pipe.stats:
            s5 = pipe.stats.get("stage5", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Index build (s)", s5.get("build_seconds"))
            mem = s5.get("memory_bytes")
            c2.metric("Index memory", f"{mem / 1024:.1f} KiB" if mem else "n/a", help="Estimated for Chroma/Qdrant" if s5.get("memory_estimated") else None)
            c3.metric("efSearch", ef_search if index != C.IDX_FLAT else "n/a")
            c4.metric("Chunks", pipe.stats.get("stage6", {}).get("count"))
            for name in ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6"):
                st.markdown(f"**{name.upper()}**")
                st.json(pipe.stats.get(name, {}), expanded=False)
        else:
            st.info("Build an index to see stage statistics.")
        files = sorted(p for p in Path(data_root).rglob("*") if p.is_file())
        st.dataframe([{"file": str(p.relative_to(data_root)), "KB": round(p.stat().st_size / 1024, 1)} for p in files], hide_index=True)

    try:
        doc_ids = [d.doc_id for d in ingest_corpora(data_root, cfg.corpora)]
    except Exception as e:  # noqa: BLE001
        doc_ids = []
        st.error(f"Could not ingest the selected corpora ({type(e).__name__}).")
    if doc_ids:
        doc_id = st.selectbox("Document", doc_ids, key="xray_doc")
        x = pipe.xray_document(doc_id)
        d = x["doc"]

        st.subheader("① Normalized corpus text (Stage 1)")
        keep = ("protocol_id", "therapeutic_area", "batch_lot", "effective_date")
        st.caption(f"type `{d['doc_type']}` · metadata `{json.dumps({k: v for k, v in d['metadata'].items() if k in keep})}`")
        stripped = [ln for ln in difflib.unified_diff(d["extracted_text"].splitlines(), d["normalized_text"].splitlines(), lineterm="", n=0)
                    if ln.startswith("-") and not ln.startswith("---")]
        r1, r2 = st.columns(2)
        r1.markdown("**Extracted** (PHI-redacted; headers/watermarks still present)")
        r1.code(d["extracted_text"][:2500], language=None)
        r2.markdown("**Normalized** (boilerplate stripped, structure kept)")
        r2.code(d["normalized_text"][:2500], language=None)
        st.write(f"Redactions applied before chunking: `{d['redactions'] or 'none'}` · stripped lines: {len(stripped)}")

        st.subheader(f"② Chunk boundaries (Stage 2 · {cfg.chunker.split(' (')[0]})")
        chunks = x["chunks"]
        if chunks and all(c["start"] is not None for c in chunks):
            out, pos = [], 0
            for c in chunks:
                out.append(d["normalized_text"][pos:c["start"]])
                out.append(f"\n⟦ chunk {c['idx']} · {c['tokens']} tok{' · ATOMIC' if c['atomic'] else ''} ⟧\n")
                pos = c["start"]
            out.append(d["normalized_text"][pos:])
            st.code("".join(out)[:4000], language=None)
        else:
            st.info("This chunker produces windows that do not map 1:1 onto the text; chunks are listed below.")
        st.dataframe([{"chunk": c["idx"], "hash": c["chunk_hash"][:12], "section": c["section"], "atomic (table/criteria)": c["atomic"],
                       "chars": len(c["text"]), "start": c["start"], "end": c["end"]} for c in chunks], hide_index=True, width="stretch")

        st.subheader(f"③ Token counts (Stage 3 · {cfg.tokenizer})")
        ts = x["token_stats"]
        t1, t2, t3 = st.columns(3)
        t1.metric("Total tokens", ts["total_tokens"])
        t2.metric("Avg / chunk", ts["avg_tokens"])
        t3.metric("Over budget", f"{ts['over_budget']} (budget {ts['budget']})")
        st.bar_chart({f"#{c['idx']}": c["tokens"] for c in chunks})
        st.dataframe([{"chunk": c["idx"], "tokens": c["tokens"], "budget": c["budget"], "over": c["over_budget"], "subword ids (head)": str(c["subword_ids_head"]),
                       "stems (head)": " ".join(c["stems_head"]), "exact codes": " ".join(c["exact_tokens"])} for c in chunks], hide_index=True, width="stretch")

        st.subheader("④ Vector dimensions (Stage 4)")
        pick = st.selectbox("Chunk", [c["idx"] for c in chunks], key="xray_chunk")
        ch = chunks[pick]
        if pipe.store is None:
            st.info("Build the index to see embeddings.")
        else:
            vec = pipe.chunk_vector(ch["chunk_hash"])
            if vec:
                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Model", vec["model"])
                v2.metric("Dimensions", vec["dim"])
                v3.metric("L2 norm", vec["l2_norm"])
                v4.metric("Source", vec["source"])
                st.caption(f"First 12 components: {vec['head']}")
            else:
                st.warning("This chunk is not in the built index (configuration differs from the build). Rebuild.")

        st.subheader(f"⑤ Index search candidates (Stage 5 · {cfg.index.split(' (')[0]})")
        probe_q = st.text_input("Probe query", "shortness of breath dose interruption", key="xray_query")
        if pipe.store is None:
            st.info("Build the index to run a probe.")
        elif probe_q:
            red = redact(probe_q)[0]  # the probe is redacted exactly like a chat query
            if red != probe_q:
                st.caption("Probe was PHI-redacted before embedding.")
            tq = pipe.trace_query(red, {k: v for k, v in filters.items() if v})
            st.caption(f"query dim {tq['query_dim']} · efSearch {tq['ef_search'] if index != C.IDX_FLAT else 'n/a'} · store {store.split(' ')[0]}")
            k1, k2, k3 = st.columns(3)
            k1.markdown("**Dense candidates**")
            k1.dataframe(tq["dense"][:10], hide_index=True)
            k2.markdown("**Lexical (BM25) candidates**" if tq["lexical"] else "**Lexical channel off for this index/embedder**")
            k2.dataframe(tq["lexical"][:10], hide_index=True)
            k3.markdown("**Final ranking**")
            k3.dataframe([{"rank": f["rank"], "score": f["rrf_or_cosine"], "chunk": f["chunk_hash"],
                           "dense": f["channels"].get("dense", {}).get("rank"), "bm25": f["channels"].get("bm25", {}).get("rank")} for f in tq["fused"]],
                         hide_index=True)

        st.subheader(f"⑥ Final vector DB payload (Stage 6 · {store.split(' ')[0]})")
        if pipe.store is None:
            st.info("Build the index to see stored payloads.")
        else:
            pay = pipe.chunk_payload(ch["chunk_hash"])
            if pay:
                shown = {k: (v[:200] + "…" if k == "text" and len(v) > 200 else v) for k, v in pay.items() if k != "stems"}
                st.json(shown)
                st.caption(f"{pipe.store.count()} points in the collection · filterable by therapeutic_area / doc_type / batch_lot / protocol_id")

# ====================================================================================== TAB 3: code-review & debug console
with tab_review:
    st.caption("Runs the Code-Review Agent: (1) checks the rules in `.claude/skills/*/SKILL.md` with executable tests, (2) static/AST audit of "
               "src/ + app.py, (3) synthetic clinical/API failure injection (offline, HTTP mocked), (4) leak scan of files on disk "
               "(including your live session key, if set).")
    if st.button("▶ Run Code-Review Agent Audit", type="primary"):
        with st.spinner("Auditing skills → static analysis → failure injection → leak scan..."):
            st.session_state["audit_report"] = run_full_audit(data_root, live_key=api_key or None, extra_dirs=[STATE_DIR, LOGS_DIR])
    rep = st.session_state.get("audit_report")
    if rep:
        sm = rep["summary"]
        (st.success if sm["overall_pass"] else st.error)("✅ ALL AUDITS PASSED" if sm["overall_pass"] else "❌ AUDIT FAILURES: see details below")
        m = st.columns(4)
        m[0].metric("Skill rules passed", sm["skill_rules"])
        m[1].metric("High static findings", sm["static_high_findings"])
        m[2].metric("Failure scenarios passed", sm["failure_scenarios"])
        m[3].metric("Leak findings", sm["leak_findings"])
        st.subheader("Skill-rule compliance")
        st.dataframe([{"skill": r["skill"], "rule": r["rule"], "result": "✅ PASS" if r["passed"] else "❌ FAIL", "evidence": r["evidence"]}
                      for r in rep["skills"]], hide_index=True, width="stretch")
        st.subheader("Synthetic clinical / API failure tests")
        for r in rep["failures"]:
            with st.expander(f"{'✅' if r['passed'] else '❌'} {r['scenario']}", expanded=not r["passed"]):
                st.write(f"**Expected:** {r['expected']}")
                st.write(f"**Observed:** {r['observed']}")
                if not r["passed"]:
                    st.error(f"Root cause: {r['root_cause']}\n\nWhere to look: {r['hint']}")
                st.dataframe(r["checks"], hide_index=True, width="stretch")
        st.subheader("Static / AST findings")
        if rep["static"]:
            st.dataframe(rep["static"], hide_index=True, width="stretch")
        else:
            st.success("No findings")
        st.subheader("On-disk leak scan (keys & PHI in state/ and logs/, live key everywhere)")
        if rep["leaks"]:
            st.error("Leaks found")
            st.dataframe(rep["leaks"], hide_index=True)
        else:
            st.success("Zero secrets or PHI found in logs, state or source files")
    with st.expander("Triage router playground (dry run, nothing is retrieved)"):
        playground = st.text_area("Inquiry", "Deviation for lot ZX20431 - what was the assay result?")
        if st.button("Route it"):
            r = route_query(playground, OpenRouterClient(api_key, triage_model, timeout=20.0, retries=2, telemetry=telemetry, purpose="triage")
                            if llm_enabled and triage_model else None)
            st.markdown(f"**{ROUTE_BADGE[r.route]}** · decided by `{r.decided_by}`")
            st.json({"redacted_query": r.redacted_query, "filters": r.filters, "missing": r.missing, "block_reason": r.block_reason,
                     "contains_phi": r.contains_phi, "trace": r.trace})

# ====================================================================================== TAB 4: governance
with tab_gov:
    st.subheader("Claude Code dev audit chain · logs/claude_dev_audit.jsonl")
    spec = importlib.util.spec_from_file_location("post_tool_audit", ROOT / "hooks" / "post_tool_audit.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    if DEV_AUDIT.exists():
        ok, msg = hook.verify(DEV_AUDIT)
        chain = [json.loads(ln) for ln in DEV_AUDIT.read_text(encoding="utf-8").splitlines() if ln.strip()]
        (st.success if ok else st.error)(f"🔗 Hash chain {'intact' if ok else 'BROKEN: ' + msg} · {len(chain)} entries")
        status = st.multiselect("Filter by pytest result", sorted({r.get("pytest", "") for r in chain}), default=[])
        view = [r for r in chain if not status or r.get("pytest") in status]
        st.dataframe([{"time (UTC)": r["ts"], "file": r["file"], "line Δ": r["line_delta"], "pytest": r["pytest"], "hash": r["hash"][:12],
                       "prev": r["prev_hash"][:12]} for r in reversed(view)], hide_index=True, width="stretch")
        st.caption("Entries record timestamp, file name and line delta only: no code, diffs or payloads.")
    else:
        st.info("No entries yet. The PostToolUse hook writes this file when Claude Code edits Python files under src/.")

    st.subheader("Runtime OpenRouter telemetry (tokens & cost)")
    calls = telemetry.read()
    if calls:
        sm = summarize(calls)
        t = sm["total"]
        m = st.columns(5)
        m[0].metric("Calls", t["calls"])
        m[1].metric("Prompt tokens", t["prompt_tokens"])
        m[2].metric("Completion tokens", t["completion_tokens"])
        m[3].metric("Cost (USD)", f"${t['cost_usd']:.6f}", help=f"Reported by OpenRouter on {t['cost_reported_calls']} of {t['calls']} calls")
        m[4].metric("Errors / 429s", t["errors"])
        st.dataframe(sm["by_purpose_model"], hide_index=True, width="stretch")
        st.bar_chart({f"{i}:{r['purpose']}": r["total_tokens"] for i, r in enumerate(calls[-40:])})
        st.dataframe(list(reversed(calls[-100:])), hide_index=True, width="stretch")
        st.caption("Telemetry stores numbers and model ids only: never prompts, answers, keys, or PHI.")
    else:
        st.info("No OpenRouter calls yet this session. Enter a key and ask a question (or press Test connection).")

    st.subheader("Runtime query audit trail · state/audit.jsonl")
    recs = audit.read(200)
    st.caption(f"{len(recs)} most recent records (redacted queries only)")
    st.dataframe(list(reversed(recs)), hide_index=True, width="stretch")


# ====================================================================================== TAB 5: HyDE
def _render_hyde(r: dict) -> None:
    res = r["result"]
    st.markdown(f"**Route:** `{r['route']}` · **HyDE model:** `{res['model'] or 'none'}`")
    if r.get("message"):
        st.info(r["message"])
        return
    if res["fallback"]:
        st.warning(f"HyDE fallback: {res['reason']}. Retrieval used the question only.")
    for i, h in enumerate(res["hypotheses"], 1):
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**Hypothesis {i}** · _LLM-generated draft, unverified, not evidence_")
            c2.metric("Confidence", f"{h['confidence']:.0%}", help="Best cosine similarity between this draft and a real indexed chunk. "
                      "Measured against your documents; not a probability that the draft is true.")
            st.progress(min(1.0, max(0.0, h["confidence"])))
            st.write(h["text"])
            if h["top_chunk"]:
                st.caption(f"Closest real chunk `{h['top_chunk']}` · {h['top_doc']}: {h['top_preview']}")
    st.subheader("Grounded answer (from retrieved documents only)")
    st.markdown(r["answer"])
    if r["sources"]:
        st.dataframe(r["sources"], hide_index=True, width="stretch")


with tab_hyde:
    st.caption("HyDE: the model drafts hypothetical passages, which are embedded to search your real documents. Drafts are never cited. "
               "Confidence is measured similarity to real chunks. Informational only: no diagnosis, treatment or regulatory determinations.")
    st.subheader("1 · Upload documents")
    ups = st.file_uploader("PDF, DOCX, Markdown, JSON or CSV", type=[e.lstrip(".") for e in ALLOWED_EXT], accept_multiple_files=True,
                           key="hyde_uploads")
    st.caption("Files are parsed in memory and PHI-redacted; only the redacted text is stored under state/uploads (raw files are not kept). "
               "Regex redaction cannot catch unlabeled free-text names: do not upload real patient data. Uploads are stored as SOP-type text "
               "and need the 'sops' corpus selected in the sidebar.")
    u1, u2 = st.columns(2)
    if u1.button("➕ Add uploads to index & rebuild", disabled=not ups):
        out = save_redacted_uploads([(f.name, f.getvalue()) for f in ups], UPLOAD_DIR)
        for name, why in out["skipped"]:
            st.warning(f"Skipped {name}: {why}")
        if out["saved"]:
            with st.spinner("Rebuilding index with uploads..."):
                try:
                    pipe.build(extra_roots=[UPLOAD_DIR])
                    st.success(f"Added {len(out['saved'])} file(s); index rebuilt: {pipe.store.count()} chunks")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Build failed (live collection untouched): {type(e).__name__}")
    if u2.button("🗑️ Delete all uploads & rebuild", disabled=not UPLOAD_DIR.exists()):
        clear_uploads(UPLOAD_DIR)
        try:
            pipe.build(extra_roots=[UPLOAD_DIR])
            st.success("Uploads deleted; index rebuilt.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Build failed: {type(e).__name__}")
    if UPLOAD_DIR.exists():
        st.caption(f"{len(list(UPLOAD_DIR.glob('*.md')))} uploaded document(s) currently indexed.")

    st.subheader("2 · Ask with HyDE")
    hyde_model = _model_picker("HyDE model", SYNTHESIS_MODELS, SONNET_MODEL, "hyde")
    if not llm_enabled:
        st.warning("No valid OpenRouter key: HyDE cannot draft hypotheses; retrieval falls back to the question only.")
    hq = st.text_input("Question", key="hyde_q", placeholder="e.g. What are the exclusion criteria in ONC-1042?")
    if st.button("Run HyDE", type="primary", disabled=not hq.strip() or pipe.store is None):
        router_llm = (OpenRouterClient(api_key, triage_model, timeout=20.0, retries=2, telemetry=telemetry, purpose="triage")
                      if llm_enabled and triage_model else None)
        tri = route_query(hq, router_llm)  # front door first: PHI redaction + boundary rules, BEFORE any HyDE/LLM drafting
        base = {"route": ROUTE_BADGE[tri.route], "result": {"hypotheses": [], "fallback": False, "reason": "", "model": ""},
                "answer": "", "sources": [], "message": ""}
        used, chunk_hashes, mode, text = dict(tri.filters), [], "none", ""
        if tri.route is Route.CLINICAL_BOUNDARY_BLOCK:
            base["message"], mode = f"🚫 {tri.message}\n\n{DISCLAIMER}", "refused"
        elif tri.route is Route.DIRECT_GREETING:
            base["message"], mode = GREETING_REPLY, "greeting"
        elif tri.route is Route.CLARIFICATION_NEEDED:
            base["message"], mode = f"❓ {tri.message}", "clarification"
        else:
            try:
                f = {**tri.filters, **{k: v for k, v in filters.items() if v}}
                used = f
                hyde_llm = OpenRouterClient(api_key, hyde_model, telemetry=telemetry, purpose="hyde") if llm_enabled and hyde_model else None
                with st.spinner("Drafting hypotheses and retrieving..."):
                    res = generate_hypotheses(tri.redacted_query, hyde_llm)
                    if not res.fallback:
                        res = score_hypotheses(pipe, res, f)
                    hits = pipe.retrieve_hyde(tri.redacted_query, [h.text for h in res.hypotheses], f)
                    synth_llm = OpenRouterClient(api_key, synth_model, telemetry=telemetry, purpose="synthesis") if llm_enabled and synth_model else None
                    ans = generate_answer(tri.redacted_query, hits, synth_llm)
                base["result"], base["answer"], mode, chunk_hashes = res.model_dump(), ans.text, ans.mode, ans.citations
                cited = set(ans.citations)
                base["sources"] = [{"doc": h.metadata.get("doc_id", ""), "section": h.metadata.get("section", ""), "chunk": h.chunk_hash[:12],
                                    "similarity": round(float(h.channels.get("dense", {}).get("score", 0.0)), 3)} for h in hits if h.chunk_hash in cited]
                text = ans.text
            except Exception as e:  # noqa: BLE001  class only; never echo payloads
                base["message"], mode = f"HyDE error: {type(e).__name__}", "error"
        audit.record(query=tri.redacted_query, route=tri.route.value, refused=tri.blocked, refuse_reason=tri.block_reason,
                     contains_phi=tri.contains_phi, redactions=tri.redactions, config_hash=cfg.hash(), filters=used, chunk_hashes=chunk_hashes,
                     model=hyde_model if mode == "llm" else "none", answer_mode=f"hyde-{mode}", answer=text or base["message"])
        st.session_state["hyde_last"] = base
    if st.session_state.get("hyde_last"):
        _render_hyde(st.session_state["hyde_last"])
