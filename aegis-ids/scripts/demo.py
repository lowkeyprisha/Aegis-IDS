"""End-to-end demo of the closed loop, in a throwaway workspace.

    python -m scripts.demo

Trains a model, streams traffic containing zero-day attacks, lets the Reporter retrain,
then streams again to show the retrained model recognising the new families.
Uses the offline reasoner (no API calls); the dashboard and scripts.run_pipeline use
Claude or GPT when a key is set in .env.
"""
from __future__ import annotations

import argparse
import tempfile
from collections import Counter

from agents.graph import AegisPipeline
from agents.reporter import ReporterAgent
from agents.services import build_services
from config.settings import Settings
from ml.data import iter_flows, mixed_stream
from ml.schema import ZERO_DAY_CLASSES
from ml.train import resolve_backend, train_initial


def run_stream(pipeline: AegisPipeline, seed: int, n: int) -> Counter[str]:
    out: Counter[str] = Counter()
    for flow in iter_flows(mixed_stream(n=n, seed=seed)):
        st = pipeline.process(flow)
        if flow.true_label in ZERO_DAY_CLASSES:
            first = st.audit_trail[0]["decision"].split(" -> ")[-1]
            out[{"investigate": "sent to Investigator", "respond": "recognised by Layer 1", "log_stop": "missed (passed as benign)"}[first]] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["gru", "xgb"], default="xgb")
    ap.add_argument("--n", type=int, default=1600)
    args = ap.parse_args()
    work = tempfile.mkdtemp(prefix="aegis-demo-")
    settings = Settings(
        _env_file=None, data_dir=work, models_dir=f"{work}/models", db_path=f"{work}/aegis.db",
        chroma_persist_dir=f"{work}/chroma", reports_dir=f"{work}/reports",
        firewall_allow_test_nets=True, firewall_dry_run=True, llm_provider="offline", retrain_min_samples=100,
    )
    sv = build_services(settings)
    backend = resolve_backend(args.backend)
    print(f"Workspace {work}\nReasoner: {sv.reasoner.name} | embedder: {sv.kb.embedder.name} | backend: {backend}")

    res = train_initial(sv.registry, backend=backend)
    print(f"\n1. Trained {res.version}: macro-F1 {res.metrics['macro_f1']} on held-out known classes "
          f"({len(res.selected_features)} features selected by XGBoost).")

    pipeline = AegisPipeline(sv)
    before = run_stream(pipeline, seed=21, n=args.n)
    print(f"\n2. Stream 1, zero-day flows with {sv.registry.active_version()}: {dict(before)}")

    report = ReporterAgent(sv).run_once()
    print(f"\n3. Reporter:\n{report.summary}")

    after = run_stream(pipeline, seed=22, n=args.n)
    print(f"\n4. Stream 2, zero-day flows with {sv.registry.active_version()}: {dict(after)}")
    print(f"\nAudit events: {sv.audit.count()} | pending approvals: {sv.actions.count('PENDING_APPROVAL')} | "
          f"pending human reviews: {sv.review_queue.count()}")


if __name__ == "__main__":
    main()
