"""Agent 1 - Triage: run the Layer-1 classifier on every flow and route it."""
from __future__ import annotations

import time

from agents.base import record
from agents.services import Services
from agents.state import AgentState
from ml.schema import NORMAL, FlowRecord


class TriageAgent:
    name = "triage"

    def __init__(self, services: Services) -> None:
        self.sv = services

    def initial_state(self, flow: FlowRecord) -> AgentState:
        context = self.sv.context.observe(flow.timestamp, flow.src_ip, flow.dst_ip, flow.dst_port)
        return AgentState(flow_id=flow.flow_id, raw_flow_metrics=dict(flow.features),
                          flow_meta=flow.meta(), flow_context=context)

    def _burst(self, state: AgentState) -> str | None:
        """Describe suspicious cross-flow behaviour of this flow's source, if any."""
        s, c = self.sv.settings, state.flow_context
        if not s.escalate_on_context:
            return None
        if c.get("src_distinct_dst_ports", 0) >= s.escalate_distinct_ports:
            return f"its source touched {c['src_distinct_dst_ports']} distinct ports in the window"
        if c.get("src_same_service_count", 0) >= s.escalate_same_service_count:
            return f"its source opened {c['src_same_service_count']} connections to this service in the window"
        if c.get("dst_distinct_sources", 0) >= s.escalate_distinct_sources and c.get("src_same_service_count", 0) >= 3:
            return f"{c['dst_distinct_sources']} sources are hitting this service at once"
        return None

    def run(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        version, clf = self.sv.registry.active()  # picks up a hot-swapped model
        pred = clf.predict_one(state.raw_flow_metrics)
        if pred.is_unknown:
            l1 = "UNKNOWN"
        elif pred.label == NORMAL:
            l1 = NORMAL
        else:
            l1 = f"KNOWN_ATTACK_{pred.label}"
        state = state.with_updates(l1_prediction=l1, l1_confidence=pred.confidence,
                                   l1_closed_set_label=pred.closed_set_label, model_version=version)

        threshold = self.sv.settings.l1_confidence_threshold
        if state.needs_investigation(threshold):
            route, why = "investigate", (
                f"Open-set rejection ({pred.reason}); nearest known class {pred.closed_set_label}."
                if pred.is_unknown else f"Confidence {pred.confidence:.2f} is below {threshold:.2f}."
            )
        elif l1 == NORMAL and (burst := self._burst(state)):
            route, why = "investigate", f"Behavioural escalation: classified benign, but {burst}."
        elif l1 == NORMAL:
            route, why = "log_stop", "High-confidence benign traffic."
        else:
            route, why = "respond", "High-confidence known attack."
        state = state.with_updates(route=route, execution_status="LOGGED" if route == "log_stop" else "PENDING")
        state = record(
            state, self.sv, self.name, "triage", decision=f"{l1} -> {route}", confidence=pred.confidence,
            reasoning=why,
            data={"l1_prediction": l1, "route": route, "closed_set_label": pred.closed_set_label,
                  "novelty": round(pred.novelty, 4), "model_version": version, **state.flow_meta},
        )
        return state.add_timing("triage", (time.perf_counter() - t0) * 1000)
