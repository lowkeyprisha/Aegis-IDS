from collections import Counter
from pathlib import Path

import pytest

from agents.graph import AegisPipeline
from agents.reporter import ReporterAgent
from ml.data import iter_flows, mixed_stream
from ml.schema import ZERO_DAY_CLASSES


def run(pipeline, n=500, seed=21):
    return [(f, pipeline.process(f)) for f in iter_flows(mixed_stream(n=n, seed=seed))]


def test_langgraph_is_used_and_matches_plain_state_machine(services, tmp_path, trained_models_dir, kb):
    import shutil

    from agents.services import build_services
    from ml.registry import ModelRegistry
    from tests.conftest import make_kb, make_settings

    lg = AegisPipeline(services, use_langgraph=True)
    assert lg.graph is not None
    other = tmp_path / "other"
    shutil.copytree(trained_models_dir, other / "models")
    sv2 = build_services(make_settings(other), kb=make_kb(), registry=ModelRegistry(other / "models"))
    plain = AegisPipeline(sv2, use_langgraph=False)
    assert plain.graph is None
    a = [(s.l1_prediction, s.route, s.suggested_label, s.execution_status) for _, s in run(lg, 250)]
    b = [(s.l1_prediction, s.route, s.suggested_label, s.execution_status) for _, s in run(plain, 250)]
    assert a == b


def test_end_to_end_stream(services):
    results = run(AegisPipeline(services), 1600)
    assert len(results) > 1500
    by_class = {}
    for flow, st in results:
        by_class.setdefault(flow.true_label, []).append(st)
        # every flow leaves a complete, timestamped audit trail
        assert st.audit_trail and st.audit_trail[0]["agent"] == "triage" and all(e["ts"] for e in st.audit_trail)
        assert st.route in ("log_stop", "done", "human_review")
        if st.execution_status in ("AUTO_BLOCKED_DRY_RUN", "PENDING_APPROVAL"):
            assert st.threat_severity is not None
    benign = by_class["NORMAL"]
    assert sum(s.final_label == "NORMAL" and not s.recommended_actions for s in benign) / len(benign) > 0.9
    scans = by_class["PORTSCAN"]
    assert sum(s.threat_severity is not None for s in scans) / len(scans) > 0.9
    zero_day = [s for c in ZERO_DAY_CLASSES for s in by_class[c]]
    flagged = sum(s.final_label != "NORMAL" or s.route == "human_review" for s in zero_day)
    assert flagged / len(zero_day) > 0.5  # most never-seen attacks are caught or escalated
    assert services.audit.count("triage") == len(results)
    assert services.actions.count("APPLIED") == 0  # dry-run: nothing was really applied
    assert Counter(s.model_version for _, s in results) == {"v001": len(results)}


def test_reporter_without_enough_data_does_not_retrain(services):
    run(AegisPipeline(services), 120)
    rep = ReporterAgent(services).run_once()
    assert not rep.decision.trigger and rep.retrain is None and services.registry.active_version() == "v001"
    assert rep.stats["flows_processed"] > 100 and "Retraining: not triggered" in rep.summary
    assert Path(rep.path).read_text(encoding="utf-8").startswith("# Aegis-IDS incident report")
    again = ReporterAgent(services).run_once()  # nothing new since the last report
    assert again.stats["flows_processed"] == 0


def test_closed_loop_retrain_and_hot_swap(services):
    services.settings.retrain_min_samples = 60
    pipeline = AegisPipeline(services)
    run(pipeline, 1600, seed=21)
    rep = ReporterAgent(services).run_once()
    assert rep.decision.trigger and rep.retrain is not None and rep.retrain.accepted, rep.summary
    assert rep.retrain.new_classes and rep.clusters and services.registry.active_version() == "v002"
    assert services.reports.latest().retrain_triggered
    assert services.audit.count("model_retrained") == 1
    # consumed samples leave the buffer; the running pipeline picks up the new model
    assert sum(services.retrain_queue.counts_by_label().get(c, 0) for c in rep.retrain.new_classes) == 0
    after = run(pipeline, 300, seed=22)
    assert {s.model_version for _, s in after} == {"v002"}
    known_now = [s for f, s in after if f.true_label in ZERO_DAY_CLASSES and s.l1_prediction.startswith("KNOWN_ATTACK_")]
    assert known_now  # some former zero-days are now recognised directly by Layer 1


def test_reporter_report_only_mode(services):
    services.settings.retrain_min_samples = 60
    run(AegisPipeline(services), 1600, seed=21)
    rep = ReporterAgent(services).run_once(allow_retrain=False)
    assert rep.decision.trigger and rep.retrain is None and services.registry.active_version() == "v001"
