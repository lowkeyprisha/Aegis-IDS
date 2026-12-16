"""Typed repositories over the shared SQLite database."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from storage.db import Database, dumps, loads, now_iso


# ----------------------------------------------------------------- audit log
class AuditEvent(BaseModel):
    id: int
    ts: str
    flow_id: Optional[str]
    agent: str
    event: str
    decision: str
    confidence: Optional[float]
    reasoning: str
    data: dict[str, Any]


class AuditLog:
    """Append-only decision log: who decided what, why, how confident, and when."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def log(
        self,
        agent: str,
        event: str,
        flow_id: str | None = None,
        decision: str = "",
        confidence: float | None = None,
        reasoning: str = "",
        data: dict[str, Any] | None = None,
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO audit_log (ts, flow_id, agent, event, decision, confidence, reasoning, data)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (now_iso(), flow_id, agent, event, decision, confidence, reasoning, dumps(data or {})),
        )
        return int(cur.lastrowid or 0)

    def query(
        self,
        since_id: int = 0,
        flow_id: str | None = None,
        event: str | None = None,
        agent: str | None = None,
        limit: int = 1000,
        newest_first: bool = False,
    ) -> list[AuditEvent]:
        sql, params = "SELECT * FROM audit_log WHERE id > ?", [since_id]
        for col, val in (("flow_id", flow_id), ("event", event), ("agent", agent)):
            if val is not None:
                sql += f" AND {col} = ?"
                params.append(val)
        sql += f" ORDER BY id {'DESC' if newest_first else 'ASC'} LIMIT ?"
        params.append(limit)
        return [self._row(r) for r in self.db.query(sql, params)]

    def count(self, event: str | None = None, since_id: int = 0) -> int:
        if event is None:
            return int(self.db.scalar("SELECT COUNT(*) FROM audit_log WHERE id > ?", (since_id,)))
        return int(
            self.db.scalar(
                "SELECT COUNT(*) FROM audit_log WHERE id > ? AND event = ?", (since_id, event)
            )
        )

    def max_id(self) -> int:
        return int(self.db.scalar("SELECT COALESCE(MAX(id), 0) FROM audit_log"))

    @staticmethod
    def _row(r: Any) -> AuditEvent:
        d = dict(r)
        d["data"] = loads(d["data"], {})
        return AuditEvent(**d)


# -------------------------------------------------------------- review queue
class ReviewItem(BaseModel):
    id: int
    flow_id: str
    created_at: str
    features: dict[str, Any]
    meta: dict[str, Any]
    context: dict[str, Any] = Field(default_factory=dict)
    summary: str
    candidates: list[dict[str, Any]]
    reason: str
    status: str
    label: Optional[str] = None
    reviewer: Optional[str] = None
    resolved_at: Optional[str] = None


class ReviewQueue:
    """Flows the Investigator was genuinely unsure about, awaiting a human label."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def add(
        self,
        flow_id: str,
        features: dict[str, Any],
        meta: dict[str, Any],
        summary: str,
        candidates: list[dict[str, Any]],
        reason: str,
        context: dict[str, Any] | None = None,
    ) -> bool:
        cur = self.db.execute(
            "INSERT OR IGNORE INTO review_queue"
            " (flow_id, created_at, features, meta, context, summary, candidates, reason)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (flow_id, now_iso(), dumps(features), dumps(meta), dumps(context or {}), summary,
             dumps(candidates), reason),
        )
        return cur.rowcount == 1

    def pending(self, limit: int = 200) -> list[ReviewItem]:
        rows = self.db.query(
            "SELECT * FROM review_queue WHERE status='pending' ORDER BY id LIMIT ?", (limit,)
        )
        return [self._row(r) for r in rows]

    def get(self, item_id: int) -> ReviewItem | None:
        rows = self.db.query("SELECT * FROM review_queue WHERE id = ?", (item_id,))
        return self._row(rows[0]) if rows else None

    def resolve(self, item_id: int, label: str, reviewer: str = "analyst") -> ReviewItem:
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"No review item {item_id}")
        if item.status != "pending":
            raise ValueError(f"Review item {item_id} is already {item.status}")
        self.db.execute(
            "UPDATE review_queue SET status='resolved', label=?, reviewer=?, resolved_at=?"
            " WHERE id=?",
            (label, reviewer, now_iso(), item_id),
        )
        resolved = self.get(item_id)
        assert resolved is not None
        return resolved

    def count(self, status: str = "pending") -> int:
        return int(
            self.db.scalar("SELECT COUNT(*) FROM review_queue WHERE status = ?", (status,))
        )

    @staticmethod
    def _row(r: Any) -> ReviewItem:
        d = dict(r)
        for k, default in (("features", {}), ("meta", {}), ("context", {}), ("candidates", [])):
            d[k] = loads(d[k], default)
        return ReviewItem(**d)


# ------------------------------------------------------------- retrain queue
class RetrainSample(BaseModel):
    id: int
    flow_id: str
    label: str
    confidence: float
    features: dict[str, Any]
    source: str
    status: str
    created_at: str


class RetrainQueue:
    """Buffer of confidently labeled samples for the next model update."""

    def __init__(self, db: Database, min_confidence: float = 0.9) -> None:
        self.db = db
        self.min_confidence = min_confidence

    def enqueue(
        self,
        flow_id: str,
        label: str,
        confidence: float,
        features: dict[str, Any],
        source: str = "agent",
    ) -> bool:
        """Returns False when below the confidence bar or a duplicate flow."""
        if not flow_id or not label:
            raise ValueError("flow_id and label are required.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1].")
        if confidence < self.min_confidence:
            return False
        cur = self.db.execute(
            "INSERT OR IGNORE INTO retrain_samples"
            " (flow_id, label, confidence, features, source, created_at) VALUES (?,?,?,?,?,?)",
            (flow_id, label, confidence, dumps(features), source, now_iso()),
        )
        return cur.rowcount == 1

    def count(self, status: str = "pending") -> int:
        return int(
            self.db.scalar("SELECT COUNT(*) FROM retrain_samples WHERE status = ?", (status,))
        )

    def counts_by_label(self, status: str = "pending") -> dict[str, int]:
        rows = self.db.query(
            "SELECT label, COUNT(*) AS n FROM retrain_samples WHERE status = ? GROUP BY label",
            (status,),
        )
        return {r["label"]: int(r["n"]) for r in rows}

    def fetch_pending(self, limit: int = 100_000) -> list[RetrainSample]:
        rows = self.db.query(
            "SELECT * FROM retrain_samples WHERE status='pending' ORDER BY id LIMIT ?", (limit,)
        )
        return [self._row(r) for r in rows]

    def mark_consumed(self, ids: list[int]) -> None:
        if not ids:
            return
        marks = ",".join("?" * len(ids))
        self.db.execute(
            f"UPDATE retrain_samples SET status='consumed' WHERE id IN ({marks})", ids
        )

    def drain(self, limit: int = 100_000) -> list[RetrainSample]:
        """Atomically fetch pending samples and mark them consumed."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM retrain_samples WHERE status='pending' ORDER BY id LIMIT ?",
                (limit,),
            ).fetchall()
            ids = [r["id"] for r in rows]
            if ids:
                marks = ",".join("?" * len(ids))
                conn.execute(
                    f"UPDATE retrain_samples SET status='consumed' WHERE id IN ({marks})", ids
                )
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(r: Any) -> RetrainSample:
        d = dict(r)
        d["features"] = loads(d["features"], {})
        return RetrainSample(**d)


# -------------------------------------------------------------------- actions
class ActionRecord(BaseModel):
    id: int
    flow_id: str
    created_at: str
    action_type: str
    target: str
    severity: str
    label: str
    payload: dict[str, Any]
    status: str  # PENDING_APPROVAL | DRY_RUN | APPLIED | REJECTED | FAILED | ADVISORY
    decided_by: Optional[str] = None
    decided_at: Optional[str] = None
    note: str = ""


class ActionStore:
    """Response actions and their approval state."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def add(
        self,
        flow_id: str,
        action_type: str,
        target: str,
        severity: str,
        label: str,
        payload: dict[str, Any],
        status: str,
        note: str = "",
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO actions (flow_id, created_at, action_type, target, severity, label,"
            " payload, status, note) VALUES (?,?,?,?,?,?,?,?,?)",
            (flow_id, now_iso(), action_type, target, severity, label, dumps(payload), status, note),
        )
        return int(cur.lastrowid or 0)

    def get(self, action_id: int) -> ActionRecord | None:
        rows = self.db.query("SELECT * FROM actions WHERE id = ?", (action_id,))
        return self._row(rows[0]) if rows else None

    def list(self, status: str | None = None, limit: int = 500) -> list[ActionRecord]:
        if status is None:
            rows = self.db.query("SELECT * FROM actions ORDER BY id DESC LIMIT ?", (limit,))
        else:
            rows = self.db.query(
                "SELECT * FROM actions WHERE status = ? ORDER BY id DESC LIMIT ?", (status, limit)
            )
        return [self._row(r) for r in rows]

    def has_active_block(self, target: str) -> bool:
        """True if this target is already blocked or awaiting approval (de-duplication)."""
        n = self.db.scalar(
            "SELECT COUNT(*) FROM actions WHERE target = ? AND action_type = 'BLOCK_IP'"
            " AND status IN ('PENDING_APPROVAL','DRY_RUN','APPLIED')",
            (target,),
        )
        return int(n) > 0

    def set_status(self, action_id: int, status: str, decided_by: str, note: str = "") -> ActionRecord:
        if self.get(action_id) is None:
            raise KeyError(f"No action {action_id}")
        self.db.execute(
            "UPDATE actions SET status=?, decided_by=?, decided_at=?, note=? WHERE id=?",
            (status, decided_by, now_iso(), note, action_id),
        )
        rec = self.get(action_id)
        assert rec is not None
        return rec

    def count(self, status: str | None = None) -> int:
        if status is None:
            return int(self.db.scalar("SELECT COUNT(*) FROM actions"))
        return int(self.db.scalar("SELECT COUNT(*) FROM actions WHERE status = ?", (status,)))

    @staticmethod
    def _row(r: Any) -> ActionRecord:
        d = dict(r)
        d["payload"] = loads(d["payload"], {})
        return ActionRecord(**d)


# -------------------------------------------------------------------- reports
class ReportRecord(BaseModel):
    id: int
    created_at: str
    summary: str
    stats: dict[str, Any]
    retrain_triggered: bool


class ReportStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add(self, summary: str, stats: dict[str, Any], retrain_triggered: bool) -> int:
        cur = self.db.execute(
            "INSERT INTO reports (created_at, summary, stats, retrain_triggered) VALUES (?,?,?,?)",
            (now_iso(), summary, dumps(stats), int(retrain_triggered)),
        )
        return int(cur.lastrowid or 0)

    def list(self, limit: int = 50) -> list[ReportRecord]:
        rows = self.db.query("SELECT * FROM reports ORDER BY id DESC LIMIT ?", (limit,))
        out = []
        for r in rows:
            d = dict(r)
            d["stats"] = loads(d["stats"], {})
            d["retrain_triggered"] = bool(d["retrain_triggered"])
            out.append(ReportRecord(**d))
        return out

    def latest(self) -> ReportRecord | None:
        items = self.list(limit=1)
        return items[0] if items else None


# ------------------------------------------------------------------ key/value
class KeyValue:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, key: str, default: str | None = None) -> str | None:
        v = self.db.scalar("SELECT v FROM kv WHERE k = ?", (key,))
        return default if v is None else str(v)

    def set(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO kv (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            (key, value),
        )
