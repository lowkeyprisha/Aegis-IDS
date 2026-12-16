"""Shared helpers for agents."""
from __future__ import annotations

from typing import Any

from agents.services import Services
from agents.state import AgentState


def record(
    state: AgentState,
    services: Services,
    agent: str,
    event: str,
    decision: str = "",
    confidence: float | None = None,
    reasoning: str = "",
    data: dict[str, Any] | None = None,
) -> AgentState:
    """Write one decision to the persistent audit log and to the state's own trail."""
    services.audit.log(agent=agent, event=event, flow_id=state.flow_id, decision=decision,
                       confidence=confidence, reasoning=reasoning, data=data)
    return state.add_audit(agent, event, decision, confidence, reasoning)
