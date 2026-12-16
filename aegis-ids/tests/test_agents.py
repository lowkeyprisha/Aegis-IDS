import json
from types import SimpleNamespace

import pytest

from agents.investigator import InvestigatorAgent
from agents.llm import (AnthropicReasoner, FallbackReasoner, InvestigationCase, OfflineReasoner, OpenAIReasoner,
                        ReasonerDecision, build_prompt, build_tools, make_reasoner)
from agents.operations import approve_action, reject_action, resolve_review
from agents.responder import ResponderAgent, rate_severity
from agents.state import AgentState
from agents.tools.flow_features import get_flow_features
from agents.tools.rag_store import KB_LABELS
from agents.triage import TriageAgent
from ml.data import generate_synthetic, iter_flows
from ml.schema import FEATURES
from tests.conftest import make_settings


def flows(cls: str, n: int = 1, seed: int = 3):
    return list(iter_flows(generate_synthetic(counts={cls: n}, seed=seed)))


def case_for(kb, cls: str, context: dict | None = None) -> InvestigationCase:
    f = flows(cls)[0]
    s = get_flow_features(f.features, f.meta(), context or {}, allow_test_nets=True)
    return InvestigationCase(flow_id=f.flow_id, summary=s.text, tags=s.tags, key_metrics=s.key_metrics,
                             l1_prediction="UNKNOWN", l1_confidence=0.4, candidates=kb.query(s.text, 4),
                             allowed_labels=KB_LABELS)


class StubReasoner:
    name = "stub"

    def __init__(self, decision: ReasonerDecision) -> None:
        self.decision, self.calls = decision, 0

    def decide(self, case):
        self.calls += 1
        return self.decision

    def narrate(self, system, prompt):
        return None


BURST = {"src_conn_count": 60, "src_distinct_dst_ports": 1, "src_same_service_count": 60, "dst_distinct_sources": 1}


# ---------------------------------------------------------------- reasoners
def test_offline_reasoner_labels_clear_case(kb):
    d = OfflineReasoner().decide(case_for(kb, "DOS_SLOWHTTPTEST", BURST))
    assert d.tool == "auto_label" and d.label == "SLOW_RATE_DOS" and d.confidence >= 0.75
    assert "Matched indicators" in d.reasoning


def test_offline_reasoner_is_unsure_without_evidence(kb):
    case = case_for(kb, "DOS_SLOWHTTPTEST").model_copy(update={"tags": ["medium"]})
    d = OfflineReasoner().decide(case)
    assert d.tool == "queue_for_human_review" and d.confidence < 0.75


def test_offline_reasoner_handles_no_candidates(kb):
    d = OfflineReasoner().decide(case_for(kb, "PORTSCAN").model_copy(update={"candidates": []}))
    assert d.tool == "queue_for_human_review"


def test_prompt_and_tool_schema(kb):
    case = case_for(kb, "PORTSCAN")
    prompt = build_prompt(case)
    assert case.summary in prompt and "Allowed labels" in prompt and "0.75" in prompt
    tools = build_tools(KB_LABELS)
    assert [t["name"] for t in tools] == ["auto_label", "queue_for_human_review"]
    assert tools[0]["input_schema"]["properties"]["label"]["enum"] == KB_LABELS


def test_anthropic_reasoner_parses_tool_use(kb, tmp_path):
    seen = {}

    class Messages:
        def create(self, **kw):
            seen.update(kw)
            return SimpleNamespace(content=[
                SimpleNamespace(type="text", text="thinking"),
                SimpleNamespace(type="tool_use", name="auto_label",
                                input={"label": "portscan", "confidence": 0.93, "reasoning": "SYN sweep"}),
            ])

    r = AnthropicReasoner(make_settings(tmp_path), client=SimpleNamespace(messages=Messages()))
    d = r.decide(case_for(kb, "PORTSCAN"))
    assert (d.tool, d.label, d.confidence) == ("auto_label", "PORTSCAN", 0.93) and d.source.startswith("anthropic:")
    assert seen["tool_choice"] == {"type": "any"} and len(seen["tools"]) == 2 and "temperature" not in seen


def test_openai_reasoner_parses_function_call(kb, tmp_path):
    call = SimpleNamespace(function=SimpleNamespace(
        name="queue_for_human_review", arguments=json.dumps({"reason": "ambiguous", "candidate_labels": ["PORTSCAN"]})))
    completions = SimpleNamespace(create=lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call], content=None))]))
    r = OpenAIReasoner(make_settings(tmp_path), client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    d = r.decide(case_for(kb, "PORTSCAN"))
    assert d.tool == "queue_for_human_review" and d.candidate_labels == ["PORTSCAN"] and d.reasoning == "ambiguous"


def test_fallback_reasoner_survives_llm_failure(kb):
    class Broken:
        name = "anthropic:x"

        def decide(self, case):
            raise TimeoutError("network down")

        def narrate(self, system, prompt):
            raise TimeoutError("network down")

    r = FallbackReasoner(Broken())
    d = r.decide(case_for(kb, "DOS_SLOWHTTPTEST", BURST))
    assert d.label == "SLOW_RATE_DOS" and "fallback after TimeoutError" in d.source and r.failures == 1
    assert r.narrate("s", "p") is None


def test_make_reasoner_offline_without_keys(tmp_path):
    assert isinstance(make_reasoner(make_settings(tmp_path)), OfflineReasoner)


# ------------------------------------------------------------------- triage
def test_triage_routes_benign_known_and_unknown(services):
    t = TriageAgent(services)
    routes = {}
    for cls in ("NORMAL", "PORTSCAN"):
        got = [t.run(t.initial_state(f)) for f in flows(cls, 25)]
        routes[cls] = max(set(s.route for s in got), key=[s.route for s in got].count)
        assert all(s.model_version == "v001" and "triage" in s.timings_ms for s in got)
    assert routes == {"NORMAL": "log_stop", "PORTSCAN": "respond"}
    weird = flows("SSH_PATATOR")[0].model_copy(update={"features": {f: 123456.0 for f in FEATURES}})
    st = t.run(t.initial_state(weird))
    assert st.l1_prediction == "UNKNOWN" and st.route == "investigate" and st.l1_closed_set_label
    assert services.audit.count("triage") == 51


def test_triage_escalates_benign_looking_burst(services, tmp_path):
    t = TriageAgent(services)
    f = flows("NORMAL")[0]
    last = None
    for i in range(25):  # the same source hammering one service
        clone = f.model_copy(update={"flow_id": f"b{i}", "timestamp": float(i), "src_ip": "203.0.113.9",
                                     "dst_ip": "10.0.0.10", "dst_port": 21})
        last = t.run(t.initial_state(clone))
    if last.l1_prediction == "NORMAL":
        assert last.route == "investigate" and "Behavioural escalation" in last.audit_trail[-1]["reasoning"]
    services.settings.escalate_on_context = False
    quiet = t.run(t.initial_state(f.model_copy(update={"flow_id": "q", "timestamp": 30.0, "src_ip": "203.0.113.9",
                                                       "dst_ip": "10.0.0.10", "dst_port": 21})))
    if quiet.l1_prediction == "NORMAL" and quiet.l1_confidence >= 0.85:
        assert quiet.route == "log_stop"


# ------------------------------------------------------------- investigator
def investigate(services, cls: str, context: dict | None = None) -> AgentState:
    f = flows(cls)[0]
    st = AgentState(flow_id=f.flow_id, raw_flow_metrics=f.features, flow_meta=f.meta(), flow_context=context or {},
                    l1_prediction="UNKNOWN", l1_confidence=0.3, l1_closed_set_label="NORMAL", route="investigate")
    return InvestigatorAgent(services).run(st)


def test_investigator_auto_labels_and_buffers_for_retraining(services):
    st = investigate(services, "DOS_SLOWHTTPTEST", BURST)
    assert st.suggested_label == "SLOW_RATE_DOS" and st.route == "respond" and st.label_confidence >= 0.75
    assert st.flow_summary and st.retrieved_context and st.similarity_score > 0 and st.investigation_notes
    ev = services.audit.query(event="auto_label")[0]
    assert ev.decision == "SLOW_RATE_DOS" and ev.reasoning and ev.confidence == st.label_confidence
    assert services.retrain_queue.count() == (1 if st.label_confidence >= 0.9 else 0)


def test_investigator_queues_when_unsure(services):
    services.reasoner = StubReasoner(ReasonerDecision(tool="queue_for_human_review", reasoning="two families fit", confidence=0.4))
    st = investigate(services, "DOS_GOLDENEYE")
    assert st.route == "human_review" and st.execution_status == "AWAITING_HUMAN_REVIEW" and st.suggested_label is None
    item = services.review_queue.pending()[0]
    assert item.flow_id == st.flow_id and item.reason == "two families fit" and item.candidates
    assert services.retrain_queue.count() == 0


@pytest.mark.parametrize("decision,problem", [
    (ReasonerDecision(tool="auto_label", label="PORTSCAN", confidence=0.5, reasoning="r"), "below 0.75"),
    (ReasonerDecision(tool="auto_label", label="RANSOMWARE", confidence=0.99, reasoning="r"), "not in the knowledge base"),
])
def test_guardrails_downgrade_unsupported_auto_labels(services, decision, problem):
    services.reasoner = StubReasoner(decision)
    st = investigate(services, "PORTSCAN")
    assert st.route == "human_review" and st.suggested_label is None
    assert problem in services.audit.query(event="queue_for_human_review")[0].reasoning


def test_guardrail_requires_label_to_be_retrieved(services):
    services.settings.rag_top_k = 1
    services.reasoner = StubReasoner(ReasonerDecision(tool="auto_label", label="BOTNET_C2", confidence=0.99, reasoning="r"))
    st = investigate(services, "PORTSCAN")
    assert st.route == "human_review"


def test_guardrail_retrieval_floor(services):
    services.settings.rag_min_similarity = 0.99
    st = investigate(services, "DOS_SLOWHTTPTEST", BURST)
    assert st.route == "human_review"


def test_investigator_benign_label_stops_without_response(services):
    services.reasoner = StubReasoner(ReasonerDecision(tool="auto_label", label="NORMAL", confidence=0.95, reasoning="benign web"))
    st = investigate(services, "NORMAL")
    assert st.suggested_label == "NORMAL" and st.route == "done" and st.execution_status == "LOGGED"
    assert services.retrain_queue.counts_by_label() == {"NORMAL": 1}


# ---------------------------------------------------------------- responder
def respond(services, label: str, src: str, dst: str = "10.0.0.10", confidence: float = 0.95, flow_id: str = "r1") -> AgentState:
    st = AgentState(flow_id=flow_id, raw_flow_metrics={}, flow_meta={"src_ip": src, "dst_ip": dst, "dst_port": 22},
                    l1_prediction="UNKNOWN", suggested_label=label, label_confidence=confidence, route="respond")
    return ResponderAgent(services).run(st)


def test_rate_severity():
    assert rate_severity("Medium", 5) == "Low" and rate_severity("Medium", 50) == "Medium"
    assert rate_severity("Medium", 90) == "High" and rate_severity("Critical", 99) == "Critical"
    assert rate_severity("High", 5) == "High"


def test_responder_auto_blocks_low_risk_in_dry_run(services):
    st = respond(services, "BRUTE_FORCE", "203.0.113.31")  # reputation 12 -> Low
    assert st.threat_severity == "Low" and st.execution_status == "AUTO_BLOCKED_DRY_RUN" and not st.human_approval_required
    act = st.recommended_actions[0]
    assert act["command"].startswith("iptables -A INPUT -s 203.0.113.31") and act["rollback"][1] == "-D"
    assert services.actions.list()[0].status == "DRY_RUN" and st.threat_intel["threat_score"] == 12
    assert [e.event for e in services.audit.query(agent="responder")] == ["threat_intel", "action"]


def test_responder_escalates_high_severity(services):
    st = respond(services, "DOS_FLOOD", "198.51.100.11")
    assert st.threat_severity == "Critical" and st.execution_status == "PENDING_APPROVAL" and st.human_approval_required
    assert services.actions.count("PENDING_APPROVAL") == 1 and services.actions.count("DRY_RUN") == 0


def test_responder_escalates_low_confidence(services):
    st = respond(services, "BRUTE_FORCE", "203.0.113.31", confidence=0.6)
    assert st.execution_status == "PENDING_APPROVAL" and "confidence" in services.actions.list()[0].note


def test_responder_suppresses_duplicate_blocks(services):
    respond(services, "BRUTE_FORCE", "203.0.113.31", flow_id="a")
    st = respond(services, "BRUTE_FORCE", "203.0.113.31", flow_id="b")
    assert st.execution_status == "ALREADY_BLOCKED" and services.actions.count() == 1


def test_responder_c2_blocks_destination_and_asks_to_isolate_host(services):
    st = respond(services, "BOTNET_C2", "10.1.7.21", dst="203.0.113.66")
    types = {a["type"]: a for a in st.recommended_actions}
    assert types["BLOCK_IP"]["apply"][2:5] == ["OUTPUT", "-d", "203.0.113.66"]
    assert types["ISOLATE_HOST"]["target"] == "10.1.7.21" and st.human_approval_required
    assert st.threat_severity == "Critical"


def test_responder_never_blocks_internal_source(services):
    st = respond(services, "PORTSCAN", "10.1.2.3", dst="10.0.0.10")
    assert st.recommended_actions[0]["type"] == "ALERT" and st.human_approval_required
    assert services.db.scalar("SELECT COUNT(*) FROM actions WHERE action_type='BLOCK_IP'") == 0


def test_responder_respects_allowlist(services):
    services.settings.firewall_allowlist = ["203.0.113.0/24"]
    st = respond(services, "BRUTE_FORCE", "203.0.113.31")
    assert st.recommended_actions[0]["type"] == "ALERT" and "allowlisted" in st.recommended_actions[0]["reason"]


def test_responder_ignores_benign(services):
    st = respond(services, "NORMAL", "203.0.113.31")
    assert st.execution_status == "LOGGED" and services.actions.count() == 0


# --------------------------------------------------------- human operations
def test_approve_and_reject_actions(services):
    respond(services, "DOS_FLOOD", "198.51.100.11", flow_id="a")
    respond(services, "DOS_FLOOD", "198.51.100.12", flow_id="b")
    first, second = [a.id for a in reversed(services.actions.list())]
    rec = approve_action(services, first, "prisha")
    assert rec.status == "DRY_RUN" and rec.decided_by == "prisha" and rec.note.startswith("iptables")
    assert reject_action(services, second, "prisha", "false positive").status == "REJECTED"
    with pytest.raises(ValueError):
        approve_action(services, first)
    with pytest.raises(KeyError):
        approve_action(services, 999)
    assert {e.event for e in services.audit.query(agent="human")} == {"action_approved", "action_rejected"}


def test_resolve_review_feeds_retraining_and_responder(services):
    services.reasoner = StubReasoner(ReasonerDecision(tool="queue_for_human_review", reasoning="unsure"))
    f = flows("FTP_PATATOR")[0]
    st = AgentState(flow_id=f.flow_id, raw_flow_metrics=f.features, flow_meta=f.meta(), l1_prediction="UNKNOWN", route="investigate")
    InvestigatorAgent(services).run(st)
    item = services.review_queue.pending()[0]
    resolved, state = resolve_review(services, item.id, "brute_force", "prisha")
    assert resolved.label == "BRUTE_FORCE" and state is not None and state.threat_severity
    assert services.retrain_queue.counts_by_label() == {"BRUTE_FORCE": 1}
    assert services.review_queue.count() == 0 and services.actions.count() >= 1


def test_resolve_review_benign_takes_no_action(services):
    services.review_queue.add("fx", {f: 0.0 for f in FEATURES}, {"src_ip": "10.1.1.1", "dst_ip": "10.0.0.10"}, "s", [], "unsure")
    _, state = resolve_review(services, services.review_queue.pending()[0].id, "NORMAL")
    assert state is None and services.actions.count() == 0 and services.retrain_queue.counts_by_label() == {"NORMAL": 1}
