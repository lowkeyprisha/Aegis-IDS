"""Dependency container handed to every agent."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agents.llm import Reasoner, make_reasoner
from agents.tools.flow_features import FlowContextTracker
from agents.tools.rag_store import AttackKnowledgeBase
from agents.tools.threat_intel import AbuseIPDBProvider, ReputationProvider, SimulatedProvider
from config.settings import Settings, get_settings
from ml.registry import ModelRegistry
from storage.db import Database
from storage.repositories import ActionStore, AuditLog, KeyValue, ReportStore, RetrainQueue, ReviewQueue


@dataclass
class Services:
    settings: Settings
    db: Database
    audit: AuditLog
    review_queue: ReviewQueue
    retrain_queue: RetrainQueue
    actions: ActionStore
    reports: ReportStore
    kv: KeyValue
    registry: ModelRegistry
    kb: AttackKnowledgeBase
    reasoner: Reasoner
    intel: ReputationProvider
    context: FlowContextTracker


def build_services(
    settings: Settings | None = None,
    *,
    db: Database | None = None,
    registry: ModelRegistry | None = None,
    kb: AttackKnowledgeBase | None = None,
    reasoner: Reasoner | None = None,
    intel: ReputationProvider | None = None,
    chroma_client: Any = None,
) -> Services:
    s = settings or get_settings()
    s.ensure_dirs()
    db = db or Database(s.db_path)
    if kb is None:
        kb = AttackKnowledgeBase(persist_dir=s.chroma_persist_dir, client=chroma_client)
        kb.seed()
    if intel is None:
        simulated = SimulatedProvider(allow_test_nets=s.firewall_allow_test_nets)
        key = s.abuseipdb_api_key.get_secret_value() if s.abuseipdb_api_key else ""
        intel = AbuseIPDBProvider(key, fallback=simulated) if key else simulated
    return Services(
        settings=s, db=db, audit=AuditLog(db), review_queue=ReviewQueue(db),
        retrain_queue=RetrainQueue(db, min_confidence=s.retrain_min_confidence),
        actions=ActionStore(db), reports=ReportStore(db), kv=KeyValue(db),
        registry=registry or ModelRegistry(s.models_dir), kb=kb,
        reasoner=reasoner or make_reasoner(s), intel=intel,
        context=FlowContextTracker(window_seconds=s.context_window_seconds),
    )
