"""Shared fixtures. Everything runs offline: hashing embedder, offline reasoner, XGBoost."""
from __future__ import annotations

import itertools

import chromadb
import pytest

from agents.services import Services, build_services
from agents.tools.embeddings import HashEmbedder
from agents.tools.rag_store import AttackKnowledgeBase
from config.settings import Settings, get_settings
from ml.registry import ModelRegistry
from ml.train import train_initial

_counter = itertools.count()


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER", "FIREWALL_ALLOWLIST"):
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_settings(tmp_path, **overrides) -> Settings:
    base = dict(
        _env_file=None, data_dir=str(tmp_path), models_dir=str(tmp_path / "models"), db_path=":memory:",
        chroma_persist_dir=str(tmp_path / "chroma"), reports_dir=str(tmp_path / "reports"),
        firewall_allow_test_nets=True, embedding_backend="hash", llm_provider="offline", l1_backend="xgb",
    )
    base.update(overrides)
    return Settings(**base)


def make_kb() -> AttackKnowledgeBase:
    kb = AttackKnowledgeBase(embedder=HashEmbedder(), client=chromadb.EphemeralClient(),
                             collection_name=f"test-kb-{next(_counter)}")
    kb.seed()
    return kb


@pytest.fixture(scope="session")
def trained_models_dir(tmp_path_factory):
    """One small XGBoost model shared by the whole test session."""
    d = tmp_path_factory.mktemp("models")
    train_initial(ModelRegistry(d), backend="xgb", n=6000, seed=7)
    return d


@pytest.fixture
def kb() -> AttackKnowledgeBase:
    return make_kb()


@pytest.fixture
def services(tmp_path, trained_models_dir, kb) -> Services:
    import shutil

    models = tmp_path / "models"
    shutil.copytree(trained_models_dir, models)  # each test may retrain without affecting others
    return build_services(make_settings(tmp_path), kb=kb, registry=ModelRegistry(models))
