"""Run the Reporter agent once, or on a schedule.

    python -m scripts.run_reporter               # once
    python -m scripts.run_reporter --every 300   # every 5 minutes
    python -m scripts.run_reporter --no-retrain  # report only
"""
from __future__ import annotations

import argparse
import time

from agents.reporter import ReporterAgent
from scripts.common import boot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=float, default=0, help="seconds between runs (0 = run once)")
    ap.add_argument("--no-retrain", action="store_true")
    args = ap.parse_args()
    _, sv = boot()
    reporter = ReporterAgent(sv)
    while True:
        report = reporter.run_once(allow_retrain=not args.no_retrain)
        print(f"\n=== Report {report.report_id} ({report.created_at}) -> {report.path}\n{report.summary}")
        if args.every <= 0:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
