"""Aegis-IDS dashboard.   streamlit run ui/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from agents.graph import AegisPipeline
from agents.operations import approve_action, reject_action, resolve_review
from agents.reporter import ReporterAgent
from agents.services import Services, build_services
from agents.tools.rag_store import KB_LABELS
from config.settings import get_settings
from ml.data import iter_flows, mixed_stream
from ml.train import resolve_backend, train_initial

st.set_page_config(page_title="Aegis-IDS", page_icon="🛡️", layout="wide")


@st.cache_resource
def services() -> Services:
    return build_services(get_settings())


@st.cache_resource
def pipeline() -> AegisPipeline:
    return AegisPipeline(services())


sv = services()
s = sv.settings
st.title("Aegis-IDS")
st.caption("Agentic intrusion detection: Triage → Investigator → Responder → Reporter")

with st.sidebar:
    st.subheader("System")
    version = sv.registry.active_version()
    st.write(f"**Model:** {version or 'not trained'}")
    st.write(f"**Reasoner:** {sv.reasoner.name}")
    st.write(f"**Embedder:** {sv.kb.embedder.name}")
    st.write(f"**Firewall:** {'dry-run' if s.firewall_dry_run else 'LIVE'}")
    if s.resolved_provider() == "offline":
        st.info("No LLM key set: the Investigator is using the offline indicator-matching reasoner.")
    if version is None:
        st.warning("No trained model yet.")
        if st.button("Train on synthetic data", type="primary"):
            with st.spinner("Training the Layer-1 classifier..."):
                res = train_initial(sv.registry, backend=resolve_backend(s.l1_backend))
            st.success(f"Trained {res.version} (macro-F1 {res.metrics['macro_f1']}).")
            st.rerun()

if sv.registry.active_version() is None:
    st.stop()

tabs = st.tabs(["Overview", "Run traffic", "Human review", "Approvals", "Audit trail", "Reports", "Models"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Flows triaged", sv.audit.count("triage"))
    c[1].metric("Auto-labelled", sv.audit.count("auto_label"))
    c[2].metric("Awaiting human review", sv.review_queue.count())
    c[3].metric("Awaiting approval", sv.actions.count("PENDING_APPROVAL"))
    c[4].metric("Retrain buffer", sv.retrain_queue.count())
    events = sv.audit.query(event="triage", limit=50_000)
    if events:
        df = pd.DataFrame([{"route": e.data.get("route"), "prediction": e.data.get("l1_prediction")} for e in events])
        left, right = st.columns(2)
        left.subheader("Triage routes")
        left.bar_chart(df["route"].value_counts(), horizontal=True)
        right.subheader("Layer-1 predictions")
        right.bar_chart(df["prediction"].value_counts(), horizontal=True)
        labels = [e.decision for e in sv.audit.query(event="auto_label", limit=50_000)]
        if labels:
            st.subheader("Investigator auto-labels")
            st.bar_chart(pd.Series(labels).value_counts(), horizontal=True)
    else:
        st.info("No traffic processed yet. Use the **Run traffic** tab.")

# --------------------------------------------------------------- run traffic
with tabs[1]:
    st.write("Stream synthetic flows (benign, known attacks and zero-day attacks) through the pipeline.")
    a, b = st.columns(2)
    n = a.slider("Flows", 100, 3000, 600, step=100)
    seed = b.number_input("Seed", value=11, step=1)
    if st.button("Run pipeline", type="primary"):
        rows = []
        bar = st.progress(0.0)
        stream = mixed_stream(n=int(n), seed=int(seed))
        for i, flow in enumerate(iter_flows(stream)):
            stt = pipeline().process(flow)
            rows.append({
                "flow": stt.flow_id, "truth": flow.true_label, "layer 1": stt.l1_prediction,
                "L1 confidence": round(stt.l1_confidence, 3), "suggested label": stt.suggested_label,
                "label confidence": stt.label_confidence, "severity": stt.threat_severity, "outcome": stt.execution_status,
                "reasoning": stt.investigation_notes[-1] if stt.investigation_notes else "",
            })
            if i % 25 == 0:
                bar.progress((i + 1) / len(stream))
        bar.empty()
        out = pd.DataFrame(rows)
        st.success(f"Processed {len(out)} flows.")
        st.bar_chart(out["outcome"].value_counts(), horizontal=True)
        st.dataframe(out, hide_index=True)

# -------------------------------------------------------------- human review
with tabs[2]:
    pending = sv.review_queue.pending(limit=50)
    st.write(f"{sv.review_queue.count()} flow(s) the Investigator was unsure about.")
    for item in pending:
        with st.expander(f"#{item.id}  {item.flow_id}  ({item.meta.get('src_ip')} → {item.meta.get('dst_ip')}:{item.meta.get('dst_port')})"):
            st.write(item.summary)
            st.caption(item.reason)
            st.dataframe(pd.DataFrame(item.candidates), hide_index=True)
            options = KB_LABELS
            default = options.index(item.candidates[0]["label"]) if item.candidates and item.candidates[0]["label"] in options else 0
            label = st.selectbox("Label", options, index=default, key=f"lab{item.id}")
            if st.button("Submit label", key=f"sub{item.id}"):
                _, state = resolve_review(sv, item.id, label)
                st.success(f"Labelled {label}." + (f" Responder: {state.execution_status}." if state else ""))
                st.rerun()

# ----------------------------------------------------------------- approvals
with tabs[3]:
    acts = sv.actions.list("PENDING_APPROVAL", limit=50)
    st.write(f"{sv.actions.count('PENDING_APPROVAL')} action(s) awaiting approval. Firewall is in "
             f"{'dry-run' if s.firewall_dry_run else 'LIVE'} mode.")
    for act in acts:
        with st.expander(f"#{act.id}  {act.action_type}  {act.target}  |  {act.label}  |  {act.severity}"):
            st.caption(act.note)
            if act.payload.get("command"):
                st.code(act.payload["command"], language="bash")
            else:
                st.write(act.payload.get("reason", ""))
            x, y = st.columns(2)
            if x.button("Approve", key=f"ok{act.id}", type="primary"):
                rec = approve_action(sv, act.id)
                st.success(f"{rec.status}: {rec.note}")
                st.rerun()
            if y.button("Reject", key=f"no{act.id}"):
                reject_action(sv, act.id)
                st.rerun()
    st.subheader("Recent actions")
    recent = sv.actions.list(limit=100)
    if recent:
        st.dataframe(pd.DataFrame([{"id": r.id, "type": r.action_type, "target": r.target, "family": r.label,
                                    "severity": r.severity, "status": r.status, "decided by": r.decided_by,
                                    "created": r.created_at} for r in recent]), hide_index=True)

# --------------------------------------------------------------- audit trail
with tabs[4]:
    q = st.text_input("Filter by flow id")
    evs = sv.audit.query(flow_id=q or None, limit=500, newest_first=True)
    st.dataframe(pd.DataFrame([{"id": e.id, "time": e.ts, "flow": e.flow_id, "agent": e.agent, "event": e.event,
                                "decision": e.decision, "confidence": e.confidence, "reasoning": e.reasoning}
                               for e in evs]), hide_index=True)

# ------------------------------------------------------------------- reports
with tabs[5]:
    allow = st.checkbox("Allow the Reporter to retrain the model", value=True)
    if st.button("Run Reporter now", type="primary"):
        with st.spinner("Reviewing the audit log..."):
            rep = ReporterAgent(sv).run_once(allow_retrain=allow)
        st.success(f"Report {rep.report_id} written.")
    for r in sv.reports.list(limit=10):
        with st.expander(f"Report {r.id}  ·  {r.created_at}" + ("  ·  model retrained" if r.retrain_triggered else "")):
            st.text(r.summary)
            st.json(r.stats, expanded=False)

# -------------------------------------------------------------------- models
with tabs[6]:
    versions = sv.registry.list_versions()
    st.dataframe(pd.DataFrame([{"version": v["version"], "active": v["active"], "backend": v["backend"],
                                "classes": ", ".join(v["classes"]), "features": v["n_features"],
                                "macro-F1": v["metrics"].get("macro_f1"), "parent": v.get("parent"),
                                "note": v.get("note"), "created": v["created_at"]} for v in versions]),
                 hide_index=True)
    st.write("Retrain buffer by label:", sv.retrain_queue.counts_by_label() or "empty")
    choice = st.selectbox("Roll back / activate a version", [v["version"] for v in versions])
    if st.button("Activate"):
        sv.registry.activate(choice)
        sv.audit.log("human", "model_activated", decision=choice, reasoning="Activated from the dashboard.")
        st.rerun()
