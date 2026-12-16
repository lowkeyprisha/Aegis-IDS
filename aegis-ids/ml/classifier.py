"""Layer-1 classifier: XGBoost feature selection -> GRU/XGBoost backbone -> open-set
rejection, so a flow is labelled NORMAL, a known attack class, or UNKNOWN.

Open-set rejection combines two tests (a flow failing either becomes UNKNOWN):

1. Score threshold, DOC-style: each class gets its own threshold from a Gaussian fitted
   to that class's training scores, ``t_c = max(0.5, 1 - alpha * std_c)``.
2. Novelty: mean distance to the k nearest training points of the predicted class
   (over all scaled features), compared with the 99th percentile of that class's own
   training distances.

This follows the DOC family that Paper 2's DOC++ belongs to; it is not a line-by-line
reimplementation of DOC++.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors

from ml.backbones import Backbone, make_backbone
from ml.preprocess import Preprocessor
from ml.schema import FEATURES, UNKNOWN

_K = 5
_MAX_REFS_PER_CLASS = 1500


@dataclass(frozen=True)
class Prediction:
    label: str  # a known class name, or UNKNOWN
    confidence: float  # in [0, 1]
    is_unknown: bool
    closed_set_label: str  # what a closed-set classifier would have forced
    score: float  # raw top class score
    novelty: float  # distance / class threshold; > 1 means out of distribution
    reason: str  # "accepted" | "low_score" | "novel"


class Layer1Classifier:
    def __init__(self, backend: str = "xgb", alpha: float = 3.0, novelty_quantile: float = 0.99, novelty_slack: float = 1.0, **backbone_kwargs: Any) -> None:
        self.backend = backend
        self.alpha = alpha
        self.novelty_quantile = novelty_quantile
        self.novelty_slack = novelty_slack
        self.backbone_kwargs = backbone_kwargs
        self.classes: list[str] = []
        self.pre = Preprocessor(FEATURES)
        self.backbone: Backbone = make_backbone(backend, **backbone_kwargs)
        self.score_thresholds: np.ndarray = np.array([])
        self.novelty_thresholds: np.ndarray = np.array([])
        self.refs: list[np.ndarray] = []
        self._nn: list[NearestNeighbors] = []
        self.metrics: dict[str, Any] = {}
        self.created_at: str = ""

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, labels: pd.Series | np.ndarray | list[str], seed: int = 0, select_features: bool = True) -> "Layer1Classifier":
        labels = np.asarray(labels, dtype=str)
        self.classes = sorted(set(labels.tolist()))
        if len(self.classes) < 2:
            raise ValueError("Need at least two classes to train.")
        cls_index = {c: i for i, c in enumerate(self.classes)}
        y = np.array([cls_index[c] for c in labels])
        self.pre = Preprocessor(FEATURES).fit(df, y, select=select_features, seed=seed)
        x_all = self.pre.transform_all(df)
        x = self.pre.select(x_all)

        counts = np.bincount(y, minlength=len(self.classes)).astype(float)
        weights = (len(y) / (len(self.classes) * counts))[y]  # class-balanced
        self.backbone = make_backbone(self.backend, **self.backbone_kwargs)
        self.backbone.fit(x, y, len(self.classes), weights, seed)

        scores = self.backbone.predict_scores(x)
        self.score_thresholds = np.empty(len(self.classes))
        for c in range(len(self.classes)):
            own = scores[y == c, c]
            std = float(np.sqrt(np.mean((own - 1.0) ** 2)))  # Gaussian mirrored around 1
            self.score_thresholds[c] = max(0.5, 1.0 - self.alpha * std)

        rng = np.random.default_rng(seed)
        self.refs, thresholds = [], []
        for c in range(len(self.classes)):
            pts = x_all[y == c]  # novelty uses every feature, not only the selected ones
            if len(pts) > _MAX_REFS_PER_CLASS:
                pts = pts[rng.choice(len(pts), _MAX_REFS_PER_CLASS, replace=False)]
            self.refs.append(pts)
        self._build_index()
        for c, pts in enumerate(self.refs):
            k = min(_K + 1, len(pts))
            dist, _ = self._nn[c].kneighbors(pts, n_neighbors=k)
            own = dist[:, 1:].mean(axis=1) if k > 1 else np.zeros(len(pts))
            thresholds.append(max(float(np.quantile(own, self.novelty_quantile)) * self.novelty_slack, 1e-6))
        self.novelty_thresholds = np.array(thresholds)
        self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return self

    def _build_index(self) -> None:
        self._nn = [NearestNeighbors(n_neighbors=min(_K + 1, len(p))).fit(p) for p in self.refs]

    # -------------------------------------------------------------- predict
    def predict_df(self, df: pd.DataFrame) -> list[Prediction]:
        if not self.classes:
            raise RuntimeError("Classifier is not trained.")
        x_all = self.pre.transform_all(df)
        x = self.pre.select(x_all)
        scores = self.backbone.predict_scores(x)
        top = scores.argmax(axis=1)
        conf = np.clip(scores[np.arange(len(x)), top], 0.0, 1.0)
        novelty = np.zeros(len(x))
        for c in np.unique(top):
            mask = top == c
            k = min(_K, len(self.refs[c]))
            dist, _ = self._nn[c].kneighbors(x_all[mask], n_neighbors=k)
            novelty[mask] = dist.mean(axis=1) / self.novelty_thresholds[c]
        out: list[Prediction] = []
        for i in range(len(x)):
            c = int(top[i])
            closed = self.classes[c]
            if novelty[i] > 1.0:
                reason, unknown = "novel", True
                confidence = float(conf[i] / novelty[i])
            elif conf[i] < self.score_thresholds[c]:
                reason, unknown, confidence = "low_score", True, float(conf[i])
            else:
                reason, unknown, confidence = "accepted", False, float(conf[i])
            out.append(Prediction(
                label=UNKNOWN if unknown else closed, confidence=round(min(max(confidence, 0.0), 1.0), 6),
                is_unknown=unknown, closed_set_label=closed, score=float(conf[i]),
                novelty=float(novelty[i]), reason=reason,
            ))
        return out

    def predict_one(self, features: dict[str, float]) -> Prediction:
        return self.predict_df(pd.DataFrame([features]))[0]

    # ------------------------------------------------------------- evaluate
    def evaluate(self, df: pd.DataFrame, labels: pd.Series | np.ndarray | list[str]) -> dict[str, Any]:
        """Closed-set quality on known classes plus how often known flows are rejected."""
        truth = np.asarray(labels, dtype=str)
        preds = self.predict_df(df)
        closed = np.array([p.closed_set_label for p in preds])
        open_ = np.array([p.label for p in preds])
        per_class = f1_score(truth, closed, labels=self.classes, average=None, zero_division=0)
        return {
            "n": int(len(truth)),
            "accuracy": round(float(accuracy_score(truth, closed)), 4),
            "macro_f1": round(float(f1_score(truth, closed, labels=self.classes, average="macro", zero_division=0)), 4),
            "per_class_f1": {c: round(float(v), 4) for c, v in zip(self.classes, per_class)},
            "known_rejected_as_unknown": round(float(np.mean(open_ == UNKNOWN)), 4),
            "open_set_accuracy": round(float(accuracy_score(truth, open_)), 4),
        }

    # ------------------------------------------------------------ save/load
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.backbone.save(d)
        np.savez_compressed(d / "refs.npz", **{f"c{i}": r for i, r in enumerate(self.refs)})
        meta = {
            "backend": self.backend, "backbone_kwargs": self.backbone_kwargs, "alpha": self.alpha,
            "novelty_quantile": self.novelty_quantile, "novelty_slack": self.novelty_slack,
            "classes": self.classes, "preprocessor": self.pre.to_dict(),
            "score_thresholds": self.score_thresholds.tolist(),
            "novelty_thresholds": self.novelty_thresholds.tolist(),
            "metrics": self.metrics, "created_at": self.created_at,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "Layer1Classifier":
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        clf = cls(
            backend=meta["backend"], alpha=meta["alpha"], novelty_quantile=meta["novelty_quantile"],
            novelty_slack=meta["novelty_slack"], **meta.get("backbone_kwargs", {}),
        )
        clf.classes = list(meta["classes"])
        clf.pre = Preprocessor.from_dict(meta["preprocessor"])
        clf.score_thresholds = np.asarray(meta["score_thresholds"], dtype=float)
        clf.novelty_thresholds = np.asarray(meta["novelty_thresholds"], dtype=float)
        clf.metrics = dict(meta.get("metrics", {}))
        clf.created_at = meta.get("created_at", "")
        with np.load(d / "refs.npz") as z:
            clf.refs = [z[f"c{i}"] for i in range(len(clf.classes))]
        clf._build_index()
        clf.backbone.load(d, len(clf.pre.selected), len(clf.classes))
        return clf
