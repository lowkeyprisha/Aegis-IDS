"""Run traffic through the four-agent pipeline.

    python -m scripts.run_pipeline --n 600            # synthetic stream incl. zero-day attacks
    python -m scripts.run_pipeline --cic data/cic/Friday.csv --n 2000
"""
from __future__ import annotations

import argparse
from collections import Counter

from agents.graph import AegisPipeline
from ml.data import iter_flows
from scripts.common import boot, load_stream


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cic", nargs="*")
    ap.add_argument("--show", type=int, default=3, help="print this many investigated flows in full")
    args = ap.parse_args()
    settings, sv = boot()
    pipeline = AegisPipeline(sv)
    print(f"Model {sv.registry.active_version()} | reasoner {sv.reasoner.name} | embedder {sv.kb.embedder.name} | "
          f"firewall dry-run {settings.firewall_dry_run}")

    routes: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    shown = 0
    for flow in iter_flows(load_stream(args.cic, args.n, args.seed)):
        st = pipeline.process(flow)
        first_route = st.audit_trail[0]["decision"].split(" -> ")[-1]
        routes[first_route] += 1
        statuses[st.execution_status] += 1
        labels[st.final_label] += 1
        if shown < args.show and st.suggested_label and st.suggested_label != "NORMAL":
            shown += 1
            print(f"\n--- {st.flow_id}: {st.l1_prediction} ({st.l1_confidence:.2f}) -> {st.suggested_label} "
                  f"({st.label_confidence:.2f}), severity {st.threat_severity}, {st.execution_status}")
            print("   ", st.flow_summary)
            print("   ", st.investigation_notes[-1])
    print(f"\nProcessed {sum(routes.values())} flows.")
    print("Triage routes:   ", dict(routes))
    print("Final labels:    ", dict(labels.most_common()))
    print("Outcomes:        ", dict(statuses.most_common()))
    print(f"Pending approvals: {sv.actions.count('PENDING_APPROVAL')} | pending human reviews: "
          f"{sv.review_queue.count()} | retrain buffer: {sv.retrain_queue.counts_by_label()}")


if __name__ == "__main__":
    main()
