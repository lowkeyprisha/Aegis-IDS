"""Human-in-the-loop CLI.

    python -m scripts.review list
    python -m scripts.review approve 12
    python -m scripts.review reject 12 --reason "false positive"
    python -m scripts.review label 4 BRUTE_FORCE
"""
from __future__ import annotations

import argparse

from agents.operations import approve_action, reject_action, resolve_review
from scripts.common import boot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    a = sub.add_parser("approve"); a.add_argument("id", type=int)
    r = sub.add_parser("reject"); r.add_argument("id", type=int); r.add_argument("--reason", default="")
    l = sub.add_parser("label"); l.add_argument("id", type=int); l.add_argument("label")
    args = ap.parse_args()
    _, sv = boot()
    if args.cmd == "list":
        print("Actions awaiting approval:")
        for act in reversed(sv.actions.list("PENDING_APPROVAL")):
            print(f"  [{act.id}] {act.action_type} {act.target} | {act.label} | {act.severity} | {act.note}")
        print("Flows awaiting a human label:")
        for it in sv.review_queue.pending():
            cands = ", ".join(f"{c['label']} ({c['score']:.2f})" for c in it.candidates[:3])
            print(f"  [{it.id}] {it.flow_id} | candidates: {cands}\n        {it.summary}")
    elif args.cmd == "approve":
        rec = approve_action(sv, args.id)
        print(f"Action {rec.id}: {rec.status} - {rec.note}")
    elif args.cmd == "reject":
        rec = reject_action(sv, args.id, reason=args.reason)
        print(f"Action {rec.id}: {rec.status}")
    else:
        item, state = resolve_review(sv, args.id, args.label)
        print(f"Review {item.id} labelled {item.label}." + (f" Responder: {state.execution_status}" if state else ""))


if __name__ == "__main__":
    main()
