"""Train the Layer-1 classifier and make it the active model.

    python -m scripts.train                          # synthetic CIC-IDS2017-style flows
    python -m scripts.train --backend xgb --n 30000
    python -m scripts.train --cic data/cic/*.csv --holdout DOS_SLOWHTTPTEST FTP_PATATOR
"""
from __future__ import annotations

import argparse
import json

from config.logging_config import configure_logging
from config.settings import get_settings
from ml.data import load_cic_ids2017
from ml.registry import ModelRegistry
from ml.train import resolve_backend, train_initial


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["gru", "xgb"], default=s.l1_backend)
    ap.add_argument("--n", type=int, default=20_000, help="synthetic training flows")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cic", nargs="*", help="CIC-IDS2017 / CSE-CIC-IDS2018 CSV files to train on instead")
    ap.add_argument("--holdout", nargs="*", default=[], help="classes to leave out of training (zero-day)")
    ap.add_argument("--max-per-class", type=int, default=20_000)
    args = ap.parse_args()
    configure_logging(s)
    s.ensure_dirs()

    df = None
    if args.cic:
        df = load_cic_ids2017(args.cic)
        df = df[~df["label"].isin(args.holdout)]
        df = df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), args.max_per_class), random_state=args.seed))
        df = df[df.groupby("label")["label"].transform("size") >= 50]  # drop classes too small to split
    backend = resolve_backend(args.backend)
    if backend != args.backend:
        print(f"PyTorch is not installed; using the '{backend}' backend instead of '{args.backend}'.")
    result = train_initial(ModelRegistry(s.models_dir), df=df, backend=backend, n=args.n, seed=args.seed)
    print(f"Trained and activated {result.version} ({result.backend}).")
    print(f"Selected {len(result.selected_features)} features: {', '.join(result.selected_features)}")
    print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()
