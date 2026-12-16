"""Scoring backbones for the Layer-1 classifier.

Both expose the same interface and return an ``(n, n_classes)`` matrix of per-class
scores in [0, 1]:

* ``GRUBackbone``  - the recurrent model of Paper 1 (two GRU layers, then dense layers)
  with a 1-vs-rest sigmoid output layer (the DOC-style head Paper 2 builds on). Needs PyTorch.
* ``XGBBackbone`` - gradient-boosted trees; fast, no PyTorch needed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Backbone(Protocol):
    name: str

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int, sample_weight: np.ndarray, seed: int) -> None: ...
    def predict_scores(self, x: np.ndarray) -> np.ndarray: ...
    def save(self, directory: Path) -> None: ...
    def load(self, directory: Path, n_features: int, n_classes: int) -> None: ...


class XGBBackbone:
    name = "xgb"

    def __init__(self, n_estimators: int = 200, max_depth: int = 6, learning_rate: float = 0.15) -> None:
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
        self.model: Any = None

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int, sample_weight: np.ndarray, seed: int) -> None:
        from xgboost import XGBClassifier

        self.model = XGBClassifier(
            objective="multi:softprob", num_class=n_classes, subsample=0.9, colsample_bytree=0.9,
            n_jobs=2, random_state=seed, verbosity=0, **self.params,
        )
        self.model.fit(x, y, sample_weight=sample_weight)

    def predict_scores(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(x), dtype=float)

    def save(self, directory: Path) -> None:
        self.model.save_model(str(directory / "backbone_xgb.json"))

    def load(self, directory: Path, n_features: int, n_classes: int) -> None:
        from xgboost import XGBClassifier

        self.model = XGBClassifier()
        self.model.load_model(str(directory / "backbone_xgb.json"))


class GRUBackbone:
    name = "gru"

    def __init__(self, hidden: int = 64, layers: int = 2, epochs: int = 60, batch_size: int = 256,
                 lr: float = 1e-2, dropout: float = 0.1) -> None:
        self.hidden, self.layers, self.epochs = hidden, layers, epochs
        self.batch_size, self.lr, self.dropout = batch_size, lr, dropout
        self.net: Any = None

    @staticmethod
    def _torch() -> Any:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "The 'gru' backend needs PyTorch. Install it (pip install torch) or set L1_BACKEND=xgb."
            ) from exc
        return torch

    def _build(self, n_features: int, n_classes: int) -> Any:
        torch = self._torch()
        hidden, layers, dropout = self.hidden, self.layers, self.dropout

        class Net(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                # Paper 1 feeds each flow as a single time step of n_features inputs.
                self.gru = torch.nn.GRU(n_features, hidden, num_layers=layers, batch_first=True,
                                        dropout=dropout if layers > 1 else 0.0)
                self.head = torch.nn.Sequential(  # dense layers -> 1-vs-rest logits
                    torch.nn.Dropout(dropout), torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                    torch.nn.Linear(hidden, n_classes),
                )

            def forward(self, x: Any) -> Any:
                _, h = self.gru(x.unsqueeze(1))
                return self.head(h[-1])

        return Net()

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int, sample_weight: np.ndarray, seed: int) -> None:
        torch = self._torch()
        torch.manual_seed(seed)
        torch.set_num_threads(2)
        self.net = self._build(x.shape[1], n_classes)
        xt = torch.tensor(x, dtype=torch.float32)
        target = torch.nn.functional.one_hot(torch.tensor(y, dtype=torch.long), n_classes).float()
        wt = torch.tensor(sample_weight, dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        batches = (len(xt) + self.batch_size - 1) // self.batch_size
        # One-cycle schedule: warm up to lr, then anneal; converges far better than a fixed lr.
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * batches)
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
        gen = torch.Generator().manual_seed(seed)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(xt), generator=gen)
            for start in range(0, len(xt), self.batch_size):
                idx = perm[start : start + self.batch_size]
                opt.zero_grad()
                loss = (loss_fn(self.net(xt[idx]), target[idx]).mean(dim=1) * wt[idx]).mean()
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval()

    def predict_scores(self, x: np.ndarray) -> np.ndarray:
        torch = self._torch()
        with torch.no_grad():
            logits = self.net(torch.tensor(x, dtype=torch.float32))
            return torch.sigmoid(logits).numpy().astype(float)

    def save(self, directory: Path) -> None:
        torch = self._torch()
        torch.save(self.net.state_dict(), directory / "backbone_gru.pt")

    def load(self, directory: Path, n_features: int, n_classes: int) -> None:
        torch = self._torch()
        self.net = self._build(n_features, n_classes)
        self.net.load_state_dict(torch.load(directory / "backbone_gru.pt", map_location="cpu"))
        self.net.eval()


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def make_backbone(name: str, **kwargs: Any) -> Backbone:
    if name == "xgb":
        return XGBBackbone(**kwargs)
    if name == "gru":
        return GRUBackbone(**kwargs)
    raise ValueError(f"Unknown backbone {name!r}; expected 'gru' or 'xgb'.")
