"""Training and clone-and-retrain for the Layer-1 classifier."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from ml.backbones import torch_available
from ml.classifier import Layer1Classifier
from ml.data import generate_synthetic
from ml.registry import ModelRegistry
from ml.schema import FEATURES, KNOWN_CLASSES


def resolve_backend(requested: str) -> str:
    """Fall back to XGBoost when the GRU backend is requested but PyTorch is absent."""
    if requested == "gru" and not torch_available():
        return "xgb"
    return requested


@dataclass
class TrainResult:
    version: str
    backend: str
    metrics: dict[str, Any]
    selected_features: list[str]


def train_initial(
    registry: ModelRegistry,
    df: pd.DataFrame | None = None,
    backend: str = "xgb",
    n: int = 20_000,
    classes: list[str] | None = None,
    seed: int = 7,
    holdout_fraction: float = 0.2,
    activate: bool = True,
    **backbone_kwargs: Any,
) -> TrainResult:
    """Train on ``df`` (FEATURES + ``label``) or, if None, on synthetic flows."""
    if df is None:
        df = generate_synthetic(n=n, classes=classes or KNOWN_CLASSES, seed=seed)
    elif classes is not None:
        df = df[df["label"].isin(classes)]
    backend = resolve_backend(backend)
    train_df, hold_df = train_test_split(df, test_size=holdout_fraction, stratify=df["label"], random_state=seed)
    clf = Layer1Classifier(backend=backend, **backbone_kwargs).fit(train_df, train_df["label"], seed=seed)
    clf.metrics = clf.evaluate(hold_df, hold_df["label"])
    version = registry.register(
        clf, train_df, train_df["label"].to_numpy(), hold_df, hold_df["label"].to_numpy(),
        parent=None, note="initial training",
    )
    if activate:
        registry.activate(version)
    return TrainResult(version, backend, clf.metrics, clf.pre.selected)


@dataclass
class RetrainResult:
    accepted: bool
    reason: str
    version: str | None = None
    parent: str | None = None
    old_macro_f1: float | None = None
    new_macro_f1: float | None = None
    new_classes: list[str] = field(default_factory=list)
    samples_used: int = 0
    used_flow_ids: list[str] = field(default_factory=list)


def retrain_with_samples(
    registry: ModelRegistry,
    samples: list[dict[str, Any]],
    min_per_class: int = 30,
    max_f1_drop: float = 0.03,
    seed: int = 7,
) -> RetrainResult:
    """Clone the active model's data, add newly labelled flows, retrain, validate, swap.

    ``samples`` are dicts with ``flow_id``, ``label`` and ``features``. A brand-new class
    is only added once it has ``min_per_class`` samples. The new model replaces the old
    one only if macro-F1 on the parent's held-out known classes drops by at most
    ``max_f1_drop``; otherwise the old model keeps serving.
    """
    parent, old_clf = registry.active()
    train_df, train_y, hold_df, hold_y = registry.load_data(parent)

    by_label: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        by_label.setdefault(str(s["label"]), []).append(s)
    usable = {
        label: items for label, items in by_label.items()
        if label in old_clf.classes or len(items) >= min_per_class
    }
    used = [s for items in usable.values() for s in items]
    if not used:
        return RetrainResult(False, "No class has enough new samples yet.", parent=parent)

    new_df = pd.DataFrame([{f: float(s["features"][f]) for f in FEATURES} for s in used])
    new_y = np.array([str(s["label"]) for s in used])
    # Keep 20% of the new samples out of training so the next retrain can validate on them.
    if len(new_df) >= 10:
        tr_idx, ho_idx = train_test_split(np.arange(len(new_df)), test_size=0.2, random_state=seed)
    else:
        tr_idx, ho_idx = np.arange(len(new_df)), np.array([], dtype=int)
    all_train = pd.concat([train_df, new_df.iloc[tr_idx]], ignore_index=True)
    all_y = np.concatenate([train_y, new_y[tr_idx]])

    clf = Layer1Classifier(backend=old_clf.backend, **old_clf.backbone_kwargs).fit(all_train, all_y, seed=seed)

    def known_f1(model: Layer1Classifier) -> float:
        preds = [p.closed_set_label for p in model.predict_df(hold_df)]
        return float(f1_score(hold_y, preds, labels=old_clf.classes, average="macro", zero_division=0))

    old_f1, new_f1 = known_f1(old_clf), known_f1(clf)
    new_classes = sorted(set(clf.classes) - set(old_clf.classes))
    if new_f1 < old_f1 - max_f1_drop:
        return RetrainResult(
            False, f"Rejected: known-class macro-F1 would drop from {old_f1:.3f} to {new_f1:.3f}.",
            parent=parent, old_macro_f1=round(old_f1, 4), new_macro_f1=round(new_f1, 4),
            new_classes=new_classes, samples_used=len(used),
        )

    all_hold = pd.concat([hold_df, new_df.iloc[ho_idx]], ignore_index=True)
    all_hold_y = np.concatenate([hold_y, new_y[ho_idx]])
    clf.metrics = clf.evaluate(all_hold, all_hold_y)
    version = registry.register(
        clf, all_train, all_y, all_hold, all_hold_y, parent=parent,
        note=f"retrained with {len(used)} new samples; new classes: {new_classes or 'none'}",
    )
    registry.activate(version)
    return RetrainResult(
        True, "Activated.", version=version, parent=parent, old_macro_f1=round(old_f1, 4),
        new_macro_f1=round(new_f1, 4), new_classes=new_classes, samples_used=len(used),
        used_flow_ids=[str(s["flow_id"]) for s in used],
    )
