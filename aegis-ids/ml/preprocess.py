"""Scaling and XGBoost-based feature selection (the Paper 1 recipe)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class Preprocessor:
    """signed-log1p -> Min-Max scaling -> keep the XGBoost-selected feature subset.

    Flow features are heavy-tailed (durations span microseconds to minutes), so a log
    transform is applied before the Min-Max scaling that Paper 1 uses. Scaled values
    are clipped to [-0.5, 1.5] rather than [0, 1] so that out-of-range inputs remain
    visible to the open-set novelty check.
    """

    def __init__(self, features: list[str]) -> None:
        self.features = list(features)
        self.selected: list[str] = list(features)
        self.lo: np.ndarray | None = None
        self.hi: np.ndarray | None = None
        self.importances: dict[str, float] = {}

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        df: pd.DataFrame,
        y: np.ndarray,
        select: bool = True,
        cumulative_importance: float = 0.95,
        min_features: int = 8,
        seed: int = 0,
    ) -> "Preprocessor":
        x = _signed_log1p(self._raw(df))
        self.lo, self.hi = x.min(axis=0), x.max(axis=0)
        if select:
            self._select(self._scale(x), y, cumulative_importance, min_features, seed)
        return self

    def _select(
        self, xs: np.ndarray, y: np.ndarray, cumulative: float, min_features: int, seed: int
    ) -> None:
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=120, max_depth=5, learning_rate=0.2, subsample=0.9,
            importance_type="gain", n_jobs=2, random_state=seed, verbosity=0,
        )
        model.fit(xs, y)
        imp = np.asarray(model.feature_importances_, dtype=float)
        imp = imp / imp.sum() if imp.sum() > 0 else np.full(len(imp), 1 / len(imp))
        self.importances = {f: round(float(v), 6) for f, v in zip(self.features, imp)}
        order = np.argsort(-imp)
        keep = int(np.searchsorted(np.cumsum(imp[order]), cumulative) + 1)
        keep = max(min(min_features, len(order)), min(keep, len(order)))
        chosen = set(order[:keep].tolist())
        self.selected = [f for i, f in enumerate(self.features) if i in chosen]

    # ------------------------------------------------------------ transform
    def transform_all(self, df: pd.DataFrame) -> np.ndarray:
        """Every feature, scaled (used by the novelty check)."""
        if self.lo is None or self.hi is None:
            raise RuntimeError("Preprocessor is not fitted.")
        return self._scale(_signed_log1p(self._raw(df))).astype(np.float32)

    def select(self, x_all: np.ndarray) -> np.ndarray:
        """Keep only the XGBoost-selected columns (the classifier's input)."""
        idx = [self.features.index(f) for f in self.selected]
        return x_all[:, idx]

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.select(self.transform_all(df))

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"Missing feature column(s): {missing}")
        x = df[self.features].to_numpy(dtype=float, na_value=0.0)
        return np.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)

    def _scale(self, x: np.ndarray) -> np.ndarray:
        assert self.lo is not None and self.hi is not None
        span = np.where(self.hi - self.lo > 1e-12, self.hi - self.lo, 1.0)
        return np.clip((x - self.lo) / span, -0.5, 1.5)

    # ------------------------------------------------------------ serialise
    def to_dict(self) -> dict[str, Any]:
        assert self.lo is not None and self.hi is not None
        return {
            "features": self.features, "selected": self.selected,
            "lo": self.lo.tolist(), "hi": self.hi.tolist(), "importances": self.importances,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Preprocessor":
        p = cls(d["features"])
        p.selected = list(d["selected"])
        p.lo, p.hi = np.asarray(d["lo"], dtype=float), np.asarray(d["hi"], dtype=float)
        p.importances = dict(d.get("importances", {}))
        return p
