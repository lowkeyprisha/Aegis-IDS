"""Human-in-the-loop operations: approve or reject actions, resolve review items."""
from __future__ import annotations

from agents.responder import ResponderAgent
from agents.services import Services
from agents.state import AgentState
from agents.tools.firewall import FirewallValidationError, apply_rule, draft_firewall_rule
from ml.schema import is_malicious
from storage.repositories import ActionRecord, ReviewItem


def approve_action(services: Services, action_id: int, approver: str = "analyst") -> ActionRecord:
    """Approve a pending action. A BLOCK_IP is re-validated and applied (dry-run by default)."""
    rec = services.actions.get(action_id)
    if rec is None:
        raise KeyError(f"No action {action_id}")
    if rec.status != "PENDING_APPROVAL":
        raise ValueError(f"Action {action_id} is {rec.status}, not pending approval.")
    if rec.action_type == "BLOCK_IP":
        try:
            rule = draft_firewall_rule(
                {"type": "BLOCK_IP", "target": rec.target, "direction": rec.payload.get("direction", "inbound"),
                 "comment": rec.payload.get("rule", {}).get("comment", "aegis-ids")},
                settings=services.settings,
            )
            status, detail = apply_rule(rule, dry_run=services.settings.firewall_dry_run)
        except FirewallValidationError as exc:
            status, detail = "FAILED", str(exc)
    else:
        status, detail = "ACKNOWLEDGED", "Advisory acknowledged; carry it out manually."
    out = services.actions.set_status(action_id, status, approver, detail)
    services.audit.log("human", "action_approved", flow_id=rec.flow_id, decision=status,
                       reasoning=f"{approver} approved {rec.action_type} on {rec.target}: {detail}",
                       data={"action_id": action_id, "target": rec.target})
    return out


def reject_action(services: Services, action_id: int, approver: str = "analyst", reason: str = "") -> ActionRecord:
    rec = services.actions.get(action_id)
    if rec is None:
        raise KeyError(f"No action {action_id}")
    if rec.status != "PENDING_APPROVAL":
        raise ValueError(f"Action {action_id} is {rec.status}, not pending approval.")
    out = services.actions.set_status(action_id, "REJECTED", approver, reason)
    services.audit.log("human", "action_rejected", flow_id=rec.flow_id, decision="REJECTED",
                       reasoning=f"{approver} rejected {rec.action_type} on {rec.target}. {reason}".strip(),
                       data={"action_id": action_id, "target": rec.target})
    return out


def resolve_review(services: Services, item_id: int, label: str, reviewer: str = "analyst") -> tuple[ReviewItem, AgentState | None]:
    """Record a human label. The sample joins the retrain buffer (a human label counts as
    full confidence) and, if malicious, the flow continues to the Responder."""
    label = label.strip().upper()
    if not label:
        raise ValueError("A label is required.")
    item = services.review_queue.resolve(item_id, label, reviewer)
    services.retrain_queue.enqueue(item.flow_id, label, 1.0, item.features, source=f"human:{reviewer}")
    services.audit.log("human", "human_label", flow_id=item.flow_id, decision=label, confidence=1.0,
                       reasoning=f"{reviewer} labelled the flow {label}.",
                       data={"label": label, "review_id": item_id, **item.meta})
    if not is_malicious(label):
        return item, None
    state = AgentState(
        flow_id=item.flow_id, raw_flow_metrics=item.features, flow_meta=item.meta, flow_context=item.context,
        l1_prediction="UNKNOWN", flow_summary=item.summary, suggested_label=label, label_confidence=1.0,
        route="respond",
    )
    return item, ResponderAgent(services).run(state)
