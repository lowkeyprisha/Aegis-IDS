"""Shared CLI plumbing."""
from __future__ import annotations

import pandas as pd

from agents.services import Services, build_services
from config.logging_config import configure_logging
from config.settings import Settings, get_settings
from ml.data import load_cic_ids2017, mixed_stream


def boot() -> tuple[Settings, Services]:
    settings = get_settings()
    configure_logging(settings)
    return settings, build_services(settings)


def load_stream(cic: list[str] | None, n: int, seed: int) -> pd.DataFrame:
    if cic:
        df = load_cic_ids2017(cic)
        return df.sample(n=min(n, len(df)), random_state=seed).sort_values("timestamp").reset_index(drop=True)
    return mixed_stream(n=n, seed=seed)
