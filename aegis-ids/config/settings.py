"""Central, typed application settings loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Severity = Literal["Low", "Medium", "High", "Critical"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LLMProvider = Literal["auto", "anthropic", "openai", "gemini", "offline"]


class Settings(BaseSettings):
    """Aegis-IDS runtime configuration.

    Env var names are the upper-cased field names (e.g. ``ANTHROPIC_API_KEY``).
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # --- LLM provider -------------------------------------------------------
    # auto = Anthropic if its key is set, else OpenAI, else Gemini, else the
    # offline indicator-matching reasoner (no network, deterministic).
    llm_provider: LLMProvider = "auto"
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-2.5-flash"
    # Gemini is called through Google's OpenAI-compatible endpoint.
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_tokens: int = Field(default=600, ge=64, le=4096)

    # --- Paths --------------------------------------------------------------
    data_dir: str = "./data"
    models_dir: str = "./models"
    db_path: str = "./data/aegis.db"
    chroma_persist_dir: str = "./data/chroma"
    reports_dir: str = "./data/reports"

    # --- Knowledge base -----------------------------------------------------
    # auto = all-MiniLM-L6-v2 if it can be loaded, else an offline hashing embedder.
    embedding_backend: Literal["auto", "minilm", "hash"] = "auto"
    embedding_model: str = "all-MiniLM-L6-v2"
    rag_top_k: int = Field(default=4, ge=1, le=10)
    # Retrieval floor: below this the Investigator may not auto-label.
    rag_min_similarity: float = Field(default=0.15, ge=0.0, le=1.0)

    # --- Layer-1 classifier -------------------------------------------------
    l1_backend: Literal["gru", "xgb"] = "xgb"
    # Triage sends a flow to the Investigator when L1 confidence is below this.
    l1_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    context_window_seconds: float = Field(default=60.0, gt=0.0)
    # Behavioural escalation: a flow the classifier calls benign is still investigated
    # when its source shows burst behaviour inside the context window. Per-flow features
    # cannot reveal a brute-force run or a sweep; only the pattern across flows can.
    escalate_on_context: bool = True
    escalate_same_service_count: int = Field(default=20, ge=2)
    escalate_distinct_ports: int = Field(default=15, ge=2)
    escalate_distinct_sources: int = Field(default=15, ge=2)

    # --- Investigator -------------------------------------------------------
    # The report's "about 75%" gate, applied to the reasoner's match confidence.
    auto_label_min_confidence: float = Field(default=0.75, ge=0.0, le=1.0)

    # --- Responder ----------------------------------------------------------
    auto_action_min_confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    human_approval_severities: list[Severity] = Field(
        default_factory=lambda: ["High", "Critical"]
    )
    firewall_allowlist: list[str] = Field(default_factory=list)
    firewall_min_prefix: int = Field(default=24, ge=8, le=32)
    # While True, rules are recorded but iptables is never invoked.
    firewall_dry_run: bool = True
    # The bundled synthetic data uses RFC 5737 documentation IPs as "attackers".
    # Set True for demos so those can be treated as blockable external hosts.
    firewall_allow_test_nets: bool = False
    abuseipdb_api_key: SecretStr | None = None

    # --- Retraining ---------------------------------------------------------
    retrain_min_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    retrain_min_samples: int = Field(default=150, ge=1)
    retrain_min_per_class: int = Field(default=30, ge=1)
    # A retrained model is rejected if known-class macro-F1 drops by more than this.
    retrain_max_f1_drop: float = Field(default=0.03, ge=0.0, le=1.0)

    # --- Logging ------------------------------------------------------------
    log_level: LogLevel = "INFO"
    log_json: bool = False

    # ------------------------------------------------------------------ API
    def resolved_provider(self) -> Literal["anthropic", "openai", "gemini", "offline"]:
        def has(key: SecretStr | None) -> bool:
            return key is not None and bool(key.get_secret_value())

        if self.llm_provider == "auto":
            if has(self.anthropic_api_key):
                return "anthropic"
            if has(self.openai_api_key):
                return "openai"
            if has(self.gemini_api_key):
                return "gemini"
            return "offline"
        return self.llm_provider

    def active_api_key(self) -> str:
        provider = self.resolved_provider()
        key = {"anthropic": self.anthropic_api_key, "openai": self.openai_api_key,
               "gemini": self.gemini_api_key}.get(provider)
        if key is None or not key.get_secret_value():
            raise RuntimeError(f"LLM provider {provider!r} has no API key configured.")
        return key.get_secret_value()

    def active_model(self) -> str:
        provider = self.resolved_provider()
        if provider == "anthropic":
            return self.anthropic_model
        if provider == "openai":
            return self.openai_model
        if provider == "gemini":
            return self.gemini_model
        return "offline-indicator-reasoner"

    def requires_human_approval(self, severity: Severity | None) -> bool:
        return severity is not None and severity in self.human_approval_severities

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.models_dir, self.reports_dir):
            Path(p).mkdir(parents=True, exist_ok=True)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor. Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
