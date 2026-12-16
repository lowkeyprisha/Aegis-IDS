"""Shared agent state for the Aegis-IDS pipeline.

The state is *frozen*: nodes never mutate it in place. They return a new instance via
``with_updates`` / ``add_note`` / ``add_audit`` (copy-on-write), which keeps the graph
deterministic and every step auditable.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ThreatSeverity = Literal["Low", "Medium", "High", "Critical"]
Route = Literal["log_stop", "investigate", "respond", "human_review", "done"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class AgentState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    # --- identity / input ---
    flow_id: str = Field(min_length=1)
    raw_flow_metrics: dict[str, Any]
    flow_meta: dict[str, Any] = Field(default_factory=dict)  # src_ip, dst_ip, dst_port, ...
    flow_context: dict[str, Any] = Field(default_factory=dict)  # sliding-window stats

    # --- Layer 1 (Triage) ---
    l1_prediction: str = Field(default="PENDING", min_length=1)  # NORMAL / KNOWN_ATTACK_x / UNKNOWN
    l1_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    l1_closed_set_label: Optional[str] = None  # nearest known class, even when rejected
    model_version: Optional[str] = None

    # --- Investigator ---
    flow_summary: Optional[str] = None
    retrieved_context: list[dict[str, Any]] = Field(default_factory=list)
    similarity_score: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    investigation_notes: list[str] = Field(default_factory=list)
    suggested_label: Optional[str] = None
    label_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    # --- Responder ---
    threat_intel: Optional[dict[str, Any]] = None
    threat_severity: Optional[ThreatSeverity] = None
    recommended_actions: list[dict[str, Any]] = Field(default_factory=list)
    human_approval_required: bool = False
    execution_status: str = "PENDING"

    # --- orchestration / audit ---
    route: Optional[Route] = None
    audit_trail: list[dict[str, Any]] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)

    @field_validator("l1_prediction")
    @classmethod
    def _normalize_prediction(cls, v: str) -> str:
        return v.upper()

    # ---- copy-on-write helpers (the only supported way to "change" state) ----
    def with_updates(self, **changes: Any) -> "AgentState":
        """Return a new, fully re-validated state with ``changes`` applied."""
        unknown = set(changes) - set(type(self).model_fields)
        if unknown:
            raise KeyError(f"Unknown AgentState field(s): {sorted(unknown)}")
        data = self.model_dump()
        data.update(changes)
        return type(self).model_validate(data)

    def add_note(self, note: str) -> "AgentState":
        return self.with_updates(investigation_notes=[*self.investigation_notes, note])

    def add_action(self, action: dict[str, Any]) -> "AgentState":
        return self.with_updates(recommended_actions=[*self.recommended_actions, action])

    def add_audit(
        self,
        agent: str,
        event: str,
        decision: str = "",
        confidence: float | None = None,
        reasoning: str = "",
    ) -> "AgentState":
        entry = {
            "ts": utc_now(),
            "agent": agent,
            "event": event,
            "decision": decision,
            "confidence": confidence,
            "reasoning": reasoning,
        }
        return self.with_updates(audit_trail=[*self.audit_trail, entry])

    def add_timing(self, stage: str, ms: float) -> "AgentState":
        return self.with_updates(timings_ms={**self.timings_ms, stage: round(ms, 3)})

    # ---- routing helpers ----
    def needs_investigation(self, threshold: float) -> bool:
        return self.l1_prediction == "UNKNOWN" or self.l1_confidence < threshold

    @property
    def is_known_attack(self) -> bool:
        return self.l1_prediction.startswith("KNOWN_ATTACK_")

    @property
    def final_label(self) -> str:
        """Best label the pipeline has for this flow."""
        if self.suggested_label:
            return self.suggested_label
        if self.is_known_attack:
            return self.l1_prediction.removeprefix("KNOWN_ATTACK_")
        return self.l1_prediction
