import pytest

from storage.db import Database
from storage.repositories import ActionStore, AuditLog, KeyValue, ReportStore, RetrainQueue, ReviewQueue


@pytest.fixture
def db():
    d = Database(":memory:")
    yield d
    d.close()


def test_audit_log_append_and_query(db):
    log = AuditLog(db)
    a = log.log("triage", "triage", flow_id="f1", decision="NORMAL -> log_stop", confidence=0.99, reasoning="benign", data={"route": "log_stop"})
    log.log("investigator", "auto_label", flow_id="f2", decision="PORTSCAN", confidence=0.9)
    assert log.count() == 2 and log.count("auto_label") == 1 and log.max_id() == a + 1
    ev = log.query(flow_id="f1")[0]
    assert ev.data == {"route": "log_stop"} and ev.confidence == 0.99 and ev.ts
    assert [e.id for e in log.query(since_id=a)] == [a + 1]
    assert log.query(newest_first=True)[0].flow_id == "f2"


def test_review_queue_lifecycle(db):
    q = ReviewQueue(db)
    assert q.add("f1", {"a": 1}, {"src_ip": "1.2.3.4"}, "summary", [{"label": "PORTSCAN", "score": 0.4}], "unsure")
    assert not q.add("f1", {}, {}, "s", [], "dup")
    item = q.pending()[0]
    assert item.features == {"a": 1} and item.candidates[0]["label"] == "PORTSCAN"
    done = q.resolve(item.id, "PORTSCAN", "prisha")
    assert done.status == "resolved" and done.label == "PORTSCAN" and q.count() == 0
    with pytest.raises(ValueError):
        q.resolve(item.id, "X")
    with pytest.raises(KeyError):
        q.resolve(999, "X")


def test_retrain_queue_threshold_dedupe_drain(db):
    q = RetrainQueue(db, min_confidence=0.9)
    assert q.enqueue("f1", "DOS", 0.97, {"a": 1})
    assert not q.enqueue("f2", "DOS", 0.5, {})  # below the bar
    assert not q.enqueue("f1", "DOS", 0.99, {})  # duplicate
    assert q.enqueue("f3", "SCAN", 0.95, {"p": [1, 2]})
    assert q.counts_by_label() == {"DOS": 1, "SCAN": 1}
    with pytest.raises(ValueError):
        q.enqueue("", "X", 0.95, {})
    with pytest.raises(ValueError):
        q.enqueue("f", "X", 1.5, {})
    drained = q.drain()
    assert [s.flow_id for s in drained] == ["f1", "f3"] and drained[1].features == {"p": [1, 2]}
    assert q.count() == 0 and q.count("consumed") == 2 and q.drain() == []


def test_action_store(db):
    a = ActionStore(db)
    i = a.add("f1", "BLOCK_IP", "198.51.100.5", "High", "DOS_FLOOD", {"command": "iptables ..."}, "PENDING_APPROVAL")
    assert a.has_active_block("198.51.100.5") and not a.has_active_block("198.51.100.6")
    assert a.count("PENDING_APPROVAL") == 1
    rec = a.set_status(i, "REJECTED", "prisha", "fp")
    assert rec.status == "REJECTED" and rec.decided_by == "prisha" and not a.has_active_block("198.51.100.5")


def test_reports_and_kv(db):
    r, kv = ReportStore(db), KeyValue(db)
    assert r.latest() is None
    r.add("summary", {"flows": 3}, True)
    assert r.latest().stats == {"flows": 3} and r.latest().retrain_triggered is True
    assert kv.get("x") is None and kv.get("x", "0") == "0"
    kv.set("x", "1"); kv.set("x", "2")
    assert kv.get("x") == "2"


def test_persists_to_disk(tmp_path):
    path = str(tmp_path / "sub" / "a.db")
    d = Database(path); AuditLog(d).log("t", "e"); d.close()
    d2 = Database(path)
    assert AuditLog(d2).count() == 1
    d2.close()
