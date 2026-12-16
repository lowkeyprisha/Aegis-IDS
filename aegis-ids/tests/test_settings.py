import pytest
from pydantic import ValidationError

from config.settings import Settings, get_settings


def make(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def test_defaults_are_safe():
    s = make()
    assert s.resolved_provider() == "offline"
    assert s.firewall_dry_run is True and s.firewall_allow_test_nets is False
    assert s.auto_label_min_confidence == 0.75 and s.retrain_min_confidence == 0.90
    assert s.active_model() == "offline-indicator-reasoner"


def test_env_loading_and_secret_hidden(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("L1_CONFIDENCE_THRESHOLD", "0.7")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    s = make()
    assert s.resolved_provider() == "openai" and s.active_api_key() == "sk-test"
    assert s.l1_confidence_threshold == 0.7 and s.log_level == "DEBUG"
    assert "sk-test" not in repr(s)


def test_auto_prefers_anthropic(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-o")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-a")
    assert make().resolved_provider() == "anthropic"


def test_missing_key_raises():
    with pytest.raises(RuntimeError):
        make(llm_provider="anthropic").active_api_key()


def test_invalid_values():
    with pytest.raises(ValidationError):
        make(l1_confidence_threshold=1.5)
    with pytest.raises(ValidationError):
        make(log_level="LOUD")


def test_human_approval_policy():
    s = make()
    assert s.requires_human_approval("Critical") and s.requires_human_approval("High")
    assert not s.requires_human_approval("Low") and not s.requires_human_approval(None)


def test_get_settings_cached():
    assert get_settings() is get_settings()
