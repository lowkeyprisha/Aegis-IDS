"""Agent 3 - Responder: turn a confirmed malicious flow into a response.

Gathers threat intelligence, rates severity, drafts a validated firewall rule and then
either applies it (dry-run by default) or parks it for human approval. High and
Critical severities always go to a human.
"""
from __future__ import annotations

import time
from typing import Any

from agents.base import record
from agents.services import Services
from agents.state import AgentState, ThreatSeverity
from agents.tools.firewall import FirewallValidationError, apply_rule, draft_firewall_rule
from agents.tools.netutil import classify_ip
from agents.tools.rag_store import profile_for_label
from ml.schema import family_of, is_malicious

_LEVELS: list[ThreatSeverity] = ["Low", "Medium", "High", "Critical"]


def rate_severity(base: str, threat_score: int) -> ThreatSeverity:
    """Family baseline, raised for a bad-reputation address and lowered for a clean one."""
    i = _LEVELS.index(base) if base in _LEVELS else 1  # type: ignore[arg-type]
    if threat_score >= 80:
        i += 1
    elif threat_score < 20 and i == 1:
        i -= 1
    return _LEVELS[max(0, min(i, len(_LEVELS) - 1))]


class ResponderAgent:
    name = "responder"

    def __init__(self, services: Services) -> None:
        self.sv = services

    def run(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        s = self.sv.settings
        label = state.final_label
        family = family_of(label)
        if not is_malicious(label):
            return state.with_updates(route="done", execution_status="LOGGED")
        confidence = state.label_confidence if state.label_confidence is not None else state.l1_confidence
        meta = state.flow_meta
        src, dst = str(meta.get("src_ip", "")), str(meta.get("dst_ip", ""))
        allow = s.firewall_allow_test_nets
        src_kind = self._kind(src, allow)
        dst_kind = self._kind(dst, allow)

        # Block the external party: the remote C2 server for an infected internal host,
        # otherwise the attacking source.
        outbound = src_kind == "internal" and dst_kind == "external"
        target, direction = (dst, "outbound") if outbound else (src, "inbound")
        target_kind = dst_kind if outbound else src_kind

        intel = self.sv.intel.lookup(target) if target_kind != "invalid" else None
        profile = profile_for_label(family)
        severity = rate_severity(profile.severity if profile else "Medium", intel.threat_score if intel else 0)
        state = state.with_updates(threat_intel=intel.model_dump() if intel else None, threat_severity=severity)
        state = record(
            state, self.sv, self.name, "threat_intel", decision=f"severity {severity}", confidence=confidence,
            reasoning=(f"{family} from {target} (reputation {intel.threat_score}/100, {intel.risk_level}, "
                       f"{intel.source})." if intel else f"{family}; no usable address for threat intel."),
            data={"family": family, "target": target, "intel": intel.model_dump() if intel else None},
        )

        actions: list[dict[str, Any]] = []
        approval_needed = False
        status = "NO_ACTION"

        rule = None
        rule_error = ""
        if target_kind == "external":
            try:
                rule = draft_firewall_rule(
                    {"type": "BLOCK_IP", "target": target, "direction": direction,
                     "comment": f"aegis {family} {state.flow_id}"[:64]},
                    settings=s,
                )
            except FirewallValidationError as exc:
                rule_error = str(exc)
        else:
            rule_error = f"{target or 'address'} is {target_kind}, so it cannot be blocked at the perimeter."

        if rule is not None:
            payload = {"type": "BLOCK_IP", "target": target, "direction": direction,
                       **rule.to_structured(dry_run=s.firewall_dry_run)}
            if self.sv.actions.has_active_block(target):
                status = "ALREADY_BLOCKED"
                state = record(state, self.sv, self.name, "duplicate_suppressed", decision=status,
                               confidence=confidence, reasoning=f"{target} already has an active or pending block.",
                               data={"target": target})
            else:
                why_approval = []
                if s.requires_human_approval(severity):
                    why_approval.append(f"severity {severity} always needs approval")
                if confidence < s.auto_action_min_confidence:
                    why_approval.append(f"confidence {confidence:.2f} is below {s.auto_action_min_confidence:.2f}")
                if why_approval:
                    approval_needed, status = True, "PENDING_APPROVAL"
                    aid = self.sv.actions.add(state.flow_id, "BLOCK_IP", target, severity, family, payload, status,
                                              note="; ".join(why_approval))
                    reasoning = "Escalated to a human: " + "; ".join(why_approval) + "."
                else:
                    applied, detail = apply_rule(rule, dry_run=s.firewall_dry_run)
                    status = {"DRY_RUN": "AUTO_BLOCKED_DRY_RUN", "APPLIED": "AUTO_BLOCKED"}.get(applied, "BLOCK_FAILED")
                    aid = self.sv.actions.add(state.flow_id, "BLOCK_IP", target, severity, family, payload, applied,
                                              note=detail)
                    reasoning = f"Auto-block ({applied}): severity {severity}, confidence {confidence:.2f}."
                actions.append({**payload, "action_id": aid, "status": status})
                state = record(state, self.sv, self.name, "action", decision=status, confidence=confidence,
                               reasoning=reasoning, data={"action_id": aid, "target": target, "severity": severity,
                                                          "command": payload["command"], "family": family})
        else:
            approval_needed, status = True, "PENDING_APPROVAL"
            advisory = {"type": "ALERT", "target": target or src, "reason": rule_error,
                        "recommendation": profile.recommended_response if profile else "Investigate."}
            aid = self.sv.actions.add(state.flow_id, "ALERT", target or src or "unknown", severity, family, advisory,
                                      status, note=rule_error)
            actions.append({**advisory, "action_id": aid, "status": status})
            state = record(state, self.sv, self.name, "action", decision="ALERT_PENDING_APPROVAL",
                           confidence=confidence, reasoning=f"No firewall rule drafted: {rule_error}",
                           data={"action_id": aid, "target": target, "severity": severity, "family": family})

        if outbound:  # the internal host itself is compromised: that is a human decision
            approval_needed = True
            iso = {"type": "ISOLATE_HOST", "target": src,
                   "reason": f"Internal host {src} is talking to a suspected {family} endpoint {dst}."}
            if not self._has_open_isolation(src):
                aid = self.sv.actions.add(state.flow_id, "ISOLATE_HOST", src, severity, family, iso,
                                          "PENDING_APPROVAL", note="Host isolation is never automatic.")
                actions.append({**iso, "action_id": aid, "status": "PENDING_APPROVAL"})
            if status in ("NO_ACTION", "ALREADY_BLOCKED"):
                status = "PENDING_APPROVAL"

        state = state.with_updates(
            recommended_actions=[*state.recommended_actions, *actions],
            human_approval_required=approval_needed, execution_status=status, route="done",
        )
        return state.add_timing("responder", (time.perf_counter() - t0) * 1000)

    @staticmethod
    def _kind(ip: str, allow_test_nets: bool) -> str:
        try:
            return classify_ip(ip, allow_test_nets)
        except ValueError:
            return "invalid"

    def _has_open_isolation(self, host: str) -> bool:
        n = self.sv.db.scalar(
            "SELECT COUNT(*) FROM actions WHERE target = ? AND action_type = 'ISOLATE_HOST'"
            " AND status = 'PENDING_APPROVAL'", (host,),
        )
        return int(n) > 0
