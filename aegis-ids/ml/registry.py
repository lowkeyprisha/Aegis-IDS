"""Versioned model store with an atomically swapped "active" pointer.

Retraining never touches the serving model: a new version is written to its own
directory, validated, and only then does ``active.json`` get replaced in one atomic
rename. Running pipelines notice the pointer change and reload - Paper 2's
"clone, retrain, swap with no downtime" update strategy.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.classifier import Layer1Classifier
from ml.schema import FEATURES


class ModelRegistry:
    def __init__(self, models_dir: str | Path) -> None:
        self.root = Path(models_dir)
        self.versions_dir = self.root / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.pointer = self.root / "active.json"
        self._lock = threading.Lock()
        self._cached: tuple[str, Layer1Classifier] | None = None

    # ------------------------------------------------------------- versions
    def list_versions(self) -> list[dict[str, Any]]:
        out = []
        active = self.active_version()
        for d in sorted(self.versions_dir.glob("v*")):
            meta_path = d / "meta.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            info = json.loads((d / "info.json").read_text(encoding="utf-8")) if (d / "info.json").exists() else {}
            out.append({
                "version": d.name, "active": d.name == active, "backend": meta["backend"],
                "classes": meta["classes"], "n_features": len(meta["preprocessor"]["selected"]),
                "created_at": meta.get("created_at", ""), "metrics": meta.get("metrics", {}), **info,
            })
        return out

    def _next_version(self) -> str:
        nums = [int(d.name[1:]) for d in self.versions_dir.glob("v*") if d.name[1:].isdigit()]
        return f"v{(max(nums) + 1 if nums else 1):03d}"

    def register(
        self,
        clf: Layer1Classifier,
        train_df: pd.DataFrame,
        train_labels: np.ndarray,
        holdout_df: pd.DataFrame,
        holdout_labels: np.ndarray,
        parent: str | None = None,
        note: str = "",
    ) -> str:
        """Persist a model together with the data needed to clone-and-retrain it."""
        with self._lock:
            version = self._next_version()
            d = self.versions_dir / version
            clf.save(d)
            np.savez_compressed(
                d / "data.npz",
                train_x=train_df[FEATURES].to_numpy(dtype=np.float32),
                train_y=np.asarray(train_labels, dtype=str),
                holdout_x=holdout_df[FEATURES].to_numpy(dtype=np.float32),
                holdout_y=np.asarray(holdout_labels, dtype=str),
            )
            info = {"parent": parent, "note": note, "n_train": int(len(train_df)), "n_holdout": int(len(holdout_df))}
            (d / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        return version

    def load_data(self, version: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
        with np.load(self.versions_dir / version / "data.npz") as z:
            return (
                pd.DataFrame(z["train_x"].astype(float), columns=FEATURES), z["train_y"].astype(str),
                pd.DataFrame(z["holdout_x"].astype(float), columns=FEATURES), z["holdout_y"].astype(str),
            )

    def load(self, version: str) -> Layer1Classifier:
        return Layer1Classifier.load(self.versions_dir / version)

    # --------------------------------------------------------------- active
    def active_version(self) -> str | None:
        if not self.pointer.exists():
            return None
        return str(json.loads(self.pointer.read_text(encoding="utf-8"))["version"])

    def activate(self, version: str) -> None:
        if not (self.versions_dir / version / "meta.json").exists():
            raise FileNotFoundError(f"Model version {version!r} does not exist.")
        payload = {"version": version, "activated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        tmp = self.pointer.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.pointer)  # atomic swap

    def active(self) -> tuple[str, Layer1Classifier]:
        """Return the serving model, reloading if the pointer moved (hot swap)."""
        version = self.active_version()
        if version is None:
            raise FileNotFoundError(
                f"No trained model in {self.root}. Run: python -m scripts.train"
            )
        with self._lock:
            if self._cached is None or self._cached[0] != version:
                self._cached = (version, self.load(version))
            return self._cached
