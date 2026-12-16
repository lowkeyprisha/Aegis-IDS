import pytest
from pydantic import ValidationError

from agents.tools.embeddings import HashEmbedder, make_embedder
from agents.tools.firewall import (FirewallRule, FirewallValidationError, actions_to_rules, apply_rule,
                                   draft_firewall_rule, firewall_rule_json_schema)
from agents.tools.flow_features import FlowContextTracker, get_flow_features
from agents.tools.netutil import classify_ip
from agents.tools.rag_store import ATTACK_PROFILES, KB_LABELS
from agents.tools.threat_intel import SimulatedProvider, query_threat_intel
from config.settings import Settings
from ml.data import generate_synthetic
from ml.schema import FEATURES


def one(cls: str, seed: int = 1) -> dict:
    return generate_synthetic(counts={cls: 1}, seed=seed).iloc[0][FEATURES].to_dict()


# ------------------------------------------------------------------ net utils
@pytest.mark.parametrize("ip,allow,kind", [
    ("10.1.2.3", False, "internal"), ("192.168.1.1", False, "internal"), ("8.8.8.8", False, "external"),
    ("127.0.0.1", False, "special"), ("224.0.0.1", False, "special"),
    ("203.0.113.7", False, "special"), ("203.0.113.7", True, "external"),
])
def test_classify_ip(ip, allow, kind):
    assert classify_ip(ip, allow) == kind


def test_classify_ip_rejects_garbage():
    with pytest.raises(ValueError):
        classify_ip("not-an-ip")


# ----------------------------------------------------------------- embeddings
def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder()
    a, b = e.embed(["port sweep of many ports"]), e.embed(["port sweep of many ports"])
    assert a == b and abs(sum(v * v for v in a[0]) - 1.0) < 1e-9
    assert isinstance(make_embedder("hash"), HashEmbedder)


# ------------------------------------------------------------- flow summaries
def test_summary_slowloris_tags():
    s = get_flow_features(one("DOS_SLOWLORIS"), {"dst_port": 80})
    assert {"long_lived", "slow_trickle", "http"} <= set(s.tags)
    assert "very long-lived connection" in s.text and s.key_metrics["dst_port"] == 80.0


def test_summary_portscan_tags_with_context():
    ctx = {"src_conn_count": 40, "src_distinct_dst_ports": 40, "src_same_service_count": 1, "dst_distinct_sources": 1}
    s = get_flow_features(one("PORTSCAN"), {"src_ip": "198.51.100.23", "dst_ip": "10.0.0.10", "dst_port": 4444},
                          ctx, allow_test_nets=True)
    assert {"probe_like", "port_sweep", "high_conn_rate", "inbound_from_external"} <= set(s.tags)


def test_summary_tolerates_missing_metrics():
    s = get_flow_features({}, {})
    assert s.text.startswith("Network flow") and "probe_like" in s.tags


def test_context_tracker_window_and_counts():
    t = FlowContextTracker(window_seconds=60)
    for i in range(20):
        ctx = t.observe(float(i), "1.1.1.1", "10.0.0.1", 1000 + i)
    assert ctx["src_conn_count"] == 20 and ctx["src_distinct_dst_ports"] == 20 and ctx["src_same_service_count"] == 1
    ctx = t.observe(500.0, "1.1.1.1", "10.0.0.1", 22)  # old entries expire
    assert ctx["src_conn_count"] == 1
    for i in range(5):
        ctx = t.observe(501.0, f"2.2.2.{i}", "10.0.0.1", 22)
    assert ctx["dst_distinct_sources"] == 6


# ------------------------------------------------------------------------ RAG
def test_seed_is_idempotent(kb):
    assert kb.count() == len(ATTACK_PROFILES)
    kb.seed()
    assert kb.count() == len(ATTACK_PROFILES)
    assert "NORMAL" in KB_LABELS and "SLOW_RATE_DOS" in KB_LABELS


@pytest.mark.parametrize("query,expected", [
    ("very long-lived connection, data trickled slowly, tiny near-empty forward payloads, web service port", "slow-rate-dos"),
    ("probe-like, SYN sent with no completed handshake, same source contacted many distinct destination ports", "portscan"),
    ("uncommon non-standard destination port, periodic beaconing at regular fixed intervals, internal host connecting outbound", "botnet-c2"),
    ("authentication login service, same source repeatedly connecting to the same service, small similar-sized payloads", "brute-force"),
])
def test_similarity_top1(kb, query, expected):
    results = kb.query(query, k=3)
    assert results[0].id == expected and 0.0 < results[0].score <= 1.0
    assert results[0].score >= results[-1].score and results[0].signals


def test_query_k_and_validation(kb):
    assert len(kb.query("port scan", k=2)) == 2
    assert len(kb.query("port scan", k=100)) == kb.count()
    with pytest.raises(ValueError):
        kb.query("   ")


def test_summary_of_real_flow_retrieves_right_family(kb):
    s = get_flow_features(one("DOS_SLOWLORIS"), {"dst_port": 80})
    assert kb.query(s.text, k=1)[0].label == "SLOW_RATE_DOS"


# --------------------------------------------------------------- threat intel
def test_reputation_deterministic_and_bounded():
    a, b = query_threat_intel("45.33.32.156"), query_threat_intel("45.33.32.156")
    assert a == b and 0 <= a.threat_score <= 100 and len(a.country) == 2 and a.source == "simulated"


def test_reputation_demo_bad_internal_and_test_nets():
    assert query_threat_intel("203.0.113.66").risk_level == "critical"
    assert query_threat_intel("192.168.1.5").is_internal
    assert SimulatedProvider(allow_test_nets=False).lookup("203.0.113.66").is_internal


@pytest.mark.parametrize("bad", ["", "999.1.1.1", "not-an-ip", "1.2.3"])
def test_reputation_rejects_malformed(bad):
    with pytest.raises(ValueError):
        query_threat_intel(bad)


# ------------------------------------------------------------------- firewall
PUBLIC = "45.155.205.233"


def cfg(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def test_basic_drop_rule_matches_spec():
    bare = FirewallRule(src=PUBLIC)
    assert bare.to_command() == f"iptables -A INPUT -s {PUBLIC} -j DROP"
    assert bare.to_command("-D") == f"iptables -D INPUT -s {PUBLIC} -j DROP"
    rule = draft_firewall_rule({"type": "BLOCK_IP", "target": PUBLIC}, cfg())
    assert rule.to_argv()[:5] == ["iptables", "-A", "INPUT", "-s", PUBLIC] and rule.to_argv()[-2:] == ["-j", "DROP"]


def test_outbound_rule_uses_output_chain_and_destination():
    rule = draft_firewall_rule({"type": "BLOCK_IP", "target": PUBLIC, "direction": "outbound"}, cfg())
    assert rule.to_argv()[:5] == ["iptables", "-A", "OUTPUT", "-d", PUBLIC]


def test_structured_output_and_schema():
    s = draft_firewall_rule({"type": "BLOCK_IP", "target": PUBLIC, "protocol": "tcp", "dst_port": 80}, cfg()).to_structured(dry_run=True)
    assert {"rule", "apply", "rollback", "command", "dry_run"} <= s.keys()
    assert "--dport" in s["apply"] and s["rollback"][1] == "-D" and s["dry_run"] is True
    assert "src" in firewall_rule_json_schema()["properties"]


@pytest.mark.parametrize("target", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.1.1", "0.0.0.0", "224.0.0.1",
                                    "203.0.113.9", "8.8.8.8", "45.0.0.0/8", "2001:db8::1", "1.2.3.4; rm -rf /", "garbage"])
def test_unsafe_targets_rejected(target):
    with pytest.raises(FirewallValidationError):
        draft_firewall_rule({"type": "BLOCK_IP", "target": target}, cfg(firewall_allowlist=["8.8.8.8"]))


def test_test_nets_blockable_only_when_enabled():
    assert draft_firewall_rule({"type": "BLOCK_IP", "target": "203.0.113.9"}, cfg(firewall_allow_test_nets=True)).src == "203.0.113.9"
    with pytest.raises(FirewallValidationError):  # the allowance never extends to private ranges
        draft_firewall_rule({"type": "BLOCK_IP", "target": "10.0.0.5"}, cfg(firewall_allow_test_nets=True))


def test_cidr_within_limit_ok():
    assert draft_firewall_rule({"type": "BLOCK_IP", "target": "45.155.205.0/24"}, cfg()).src == "45.155.205.0/24"


@pytest.mark.parametrize("action", [
    {"type": "FORMAT_DISK", "target": PUBLIC}, {"type": "BLOCK_IP"},
    {"type": "BLOCK_IP", "target": PUBLIC, "comment": "x; reboot"},
    {"type": "BLOCK_IP", "target": PUBLIC, "dst_port": 80},
    {"type": "BLOCK_IP", "target": PUBLIC, "protocol": "tcp", "dst_port": 70000},
])
def test_bad_actions_rejected(action):
    with pytest.raises((FirewallValidationError, ValidationError)):
        draft_firewall_rule(action, cfg())


def test_batch_reports_errors_not_silent():
    rules, errors = actions_to_rules([{"type": "BLOCK_IP", "target": PUBLIC}, {"type": "BLOCK_IP", "target": "10.0.0.1"}], cfg())
    assert len(rules) == 1 and len(errors) == 1 and "10.0.0.1" in errors[0]["action"]


def test_apply_rule_dry_run_executes_nothing(monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise AssertionError("iptables must not run in dry-run mode")

    monkeypatch.setattr(subprocess, "run", boom)
    status, detail = apply_rule(FirewallRule(src=PUBLIC), dry_run=True)
    assert status == "DRY_RUN" and detail.startswith("iptables -A INPUT")


def test_apply_rule_live_uses_argv_without_shell(monkeypatch):
    import subprocess

    seen = {}

    def fake(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw

    monkeypatch.setattr(subprocess, "run", fake)
    status, _ = apply_rule(FirewallRule(src=PUBLIC), dry_run=False)
    assert status == "APPLIED" and seen["argv"][0] == "iptables" and "shell" not in seen["kw"]
