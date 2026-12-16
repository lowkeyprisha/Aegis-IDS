import pytest
from pydantic import ValidationError

from agents.state import AgentState


@pytest.fixture
def base() -> dict:
    return {"flow_id": "flow-001", "raw_flow_metrics": {"duration": 1.2, "flags": ["SYN"]},
            "l1_prediction": "KNOWN_ATTACK_DOS", "l1_confidence": 0.91}


def test_initialization_and_defaults(base):
    s = AgentState(**base)
    assert s.investigation_notes == [] and s.recommended_actions == [] and s.audit_trail == []
    assert s.suggested_label is None and s.threat_severity is None
    assert s.human_approval_required is False and s.execution_status == "PENDING"


def test_minimal_construction():
    s = AgentState(flow_id="x", raw_flow_metrics={})
    assert s.l1_prediction == "PENDING" and s.l1_confidence == 0.0


def test_default_lists_not_shared(base):
    assert AgentState(**base).investigation_notes is not AgentState(**base).investigation_notes


def test_prediction_normalized(base):
    assert AgentState(**{**base, "l1_prediction": " normal "}).l1_prediction == "NORMAL"


@pytest.mark.parametrize("conf", [-0.01, 1.01])
def test_confidence_bounds(base, conf):
    with pytest.raises(ValidationError):
        AgentState(**{**base, "l1_confidence": conf})


def test_invalid_values_rejected(base):
    with pytest.raises(ValidationError):
        AgentState(**base, threat_severity="Extreme")
    with pytest.raises(ValidationError):
        AgentState(**{**base, "flow_id": ""})
    with pytest.raises(ValidationError):
        AgentState(**base, bogus=1)
    with pytest.raises(ValidationError):
        AgentState(flow_id="x")


def test_attribute_assignment_blocked(base):
    s = AgentState(**base)
    with pytest.raises(ValidationError):
        s.l1_confidence = 0.1  # type: ignore[misc]


def test_with_updates_returns_new_validated_instance(base):
    s = AgentState(**base)
    s2 = s.with_updates(threat_severity="High", human_approval_required=True)
    assert s2 is not s and s.threat_severity is None and s2.threat_severity == "High"
    with pytest.raises(ValidationError):
        s.with_updates(l1_confidence=5)
    with pytest.raises(KeyError):
        s.with_updates(nope=1)


def test_helpers_do_not_mutate_original(base):
    s = AgentState(**base)
    s2 = s.add_note("n").add_action({"type": "BLOCK_IP"}).add_audit("triage", "e", "d", 0.9, "why").add_timing("triage", 1.23456)
    assert s.investigation_notes == [] and s.recommended_actions == [] and s.audit_trail == [] and s.timings_ms == {}
    assert s2.investigation_notes == ["n"] and s2.audit_trail[0]["agent"] == "triage" and s2.audit_trail[0]["ts"]
    assert s2.timings_ms == {"triage": 1.235}


def test_input_and_nested_containers_are_isolated(base):
    metrics = base["raw_flow_metrics"]
    s = AgentState(**base)
    metrics["duration"] = 999
    assert s.raw_flow_metrics["duration"] == 1.2
    s2 = s.with_updates(execution_status="DONE")
    s2.raw_flow_metrics["flags"].append("ACK")
    assert s.raw_flow_metrics["flags"] == ["SYN"]


def test_json_roundtrip(base):
    s = AgentState(**base).add_note("hello")
    assert AgentState.model_validate_json(s.model_dump_json()) == s


@pytest.mark.parametrize("pred,conf,expected", [("NORMAL", 0.99, False), ("NORMAL", 0.5, True), ("UNKNOWN", 0.99, True)])
def test_needs_investigation(base, pred, conf, expected):
    assert AgentState(**{**base, "l1_prediction": pred, "l1_confidence": conf}).needs_investigation(0.85) is expected


def test_final_label(base):
    assert AgentState(**base).final_label == "DOS"
    assert AgentState(**base, suggested_label="PORTSCAN").final_label == "PORTSCAN"
    assert AgentState(**{**base, "l1_prediction": "NORMAL"}).final_label == "NORMAL"
