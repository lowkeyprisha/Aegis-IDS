import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def test_dashboard_renders_without_errors(tmp_path, trained_models_dir, monkeypatch):
    shutil.copytree(trained_models_dir, tmp_path / "models")
    for k, v in {"DATA_DIR": tmp_path, "MODELS_DIR": tmp_path / "models", "DB_PATH": tmp_path / "a.db",
                 "CHROMA_PERSIST_DIR": tmp_path / "chroma", "REPORTS_DIR": tmp_path / "reports",
                 "EMBEDDING_BACKEND": "hash", "LLM_PROVIDER": "offline", "FIREWALL_ALLOW_TEST_NETS": "true"}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.chdir(tmp_path)  # no stray .env
    at = AppTest.from_file(str(Path(__file__).parents[1] / "ui" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Aegis-IDS" and len(at.tabs) == 7
    run_button = next(b for b in at.button if b.label == "Run pipeline")
    at.slider[0].set_value(100)
    run_button.click().run()
    assert not at.exception, at.exception
    assert any("Processed" in s.value for s in at.success)
