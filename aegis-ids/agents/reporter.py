"""Agent 4 - Reporter: runs on a schedule, not per flow.

Reviews everything logged since its last run, writes a plain-language incident report,
and decides on its own whether enough confidently labelled data has accumulated to
retrain the Layer-1 classifier. If so it clones, retrains, validates and hot-swaps the
model (Paper 2's phase 4).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agents.services import Services
from ml.train import RetrainResult, retrain_with_samples
from storage.db import now_iso

_KV_CURSOR = "reporter_last_audit_id"
_MIN_CLUSTER_FLOWS = 5  # fewer similar unknown flows than this are not reported as a cluster
_NARRATOR_SYSTEM = (
    "You write short incident reports for a security operations team. Using only the "
    "statistics provided, write a factual plain-language summary of at most 150 words. "
    "Do not invent numbers or events."
)


@dataclass
class RetrainDecision:
    trigger: bool
    reason: str
    pending_total: int
    pending_by_label: dict[str, int]


@dataclass
class Report:
    created_at: str
    stats: dict[str, Any]
    summary: str
    decision: RetrainDecision
    retrain: RetrainResult | None = None
    report_id: int | None = None
    path: str | None = None
    clusters: list[dict[str, Any]] = field(default_factory=list)


class ReporterAgent:
    name = "reporter"

    def __init__(self, services: Services) -> None:
        self.sv = services

    # ----------------------------------------------------------- log review
    def collect_stats(self, since_id: int) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
        events = self.sv.audit.query(since_id=since_id, limit=1_000_000)
        last_id = events[-1].id if events else since_id
        routes: Counter[str] = Counter()
        l1: Counter[str] = Counter()
        auto: Counter[str] = Counter()
        outcomes: Counter[str] = Counter()
        severities: Counter[str] = Counter()
        human_labels: Counter[str] = Counter()
        reviews = 0
        confidences: list[float] = []
        groups: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "ports": Counter(), "sources": Counter(), "conf": []})
        for e in events:
            if e.event == "triage":
                routes[str(e.data.get("route"))] += 1
                l1[str(e.data.get("l1_prediction"))] += 1
            elif e.event == "auto_label":
                auto[e.decision] += 1
                if e.confidence is not None:
                    confidences.append(e.confidence)
                # A "new attack cluster": flows the classifier did not know, grouped by family.
                if e.data.get("malicious") and not str(e.data.get("l1_prediction", "")).startswith("KNOWN_ATTACK_"):
                    g = groups[e.decision]
                    g["n"] += 1
                    g["ports"][e.data.get("dst_port")] += 1
                    g["sources"][e.data.get("src_ip")] += 1
                    if e.confidence is not None:
                        g["conf"].append(e.confidence)
            elif e.event == "queue_for_human_review":
                reviews += 1
            elif e.event == "action":
                outcomes[e.decision] += 1
                severities[str(e.data.get("severity"))] += 1
            elif e.event == "human_label":
                human_labels[e.decision] += 1
        clusters = []
        big = {l: g for l, g in groups.items() if g["n"] >= _MIN_CLUSTER_FLOWS}
        for i, (label, g) in enumerate(sorted(big.items(), key=lambda kv: -kv[1]["n"])):
            port, port_n = g["ports"].most_common(1)[0]
            clusters.append({
                "cluster": chr(ord("A") + i), "label": label, "flows": g["n"], "top_port": port,
                "top_port_share": round(port_n / g["n"], 2), "sources": len(g["sources"]),
                "mean_confidence": round(sum(g["conf"]) / len(g["conf"]), 3) if g["conf"] else None,
            })
        investigated = sum(auto.values()) + reviews
        stats = {
            "audit_range": [since_id + 1, last_id], "events": len(events),
            "flows_processed": sum(routes.values()), "routes": dict(routes), "l1_predictions": dict(l1),
            "auto_labels": dict(auto), "sent_to_human_review": reviews, "human_labels": dict(human_labels),
            "investigated": investigated,
            "auto_label_rate": round(sum(auto.values()) / investigated, 3) if investigated else None,
            "mean_auto_label_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
            "response_outcomes": dict(outcomes), "severities": dict(severities),
            "pending_approvals": self.sv.actions.count("PENDING_APPROVAL"),
            "pending_reviews": self.sv.review_queue.count("pending"),
            "model_version": self.sv.registry.active_version(),
        }
        return stats, clusters, last_id

    # ------------------------------------------------------- retrain decision
    def decide_retrain(self) -> RetrainDecision:
        s = self.sv.settings
        by_label = self.sv.retrain_queue.counts_by_label("pending")
        total = sum(by_label.values())
        _, clf = self.sv.registry.active()
        new_ready = {l: n for l, n in by_label.items() if l not in clf.classes and n >= s.retrain_min_per_class}
        if total < s.retrain_min_samples:
            return RetrainDecision(False, f"Only {total} confident samples buffered; {s.retrain_min_samples} needed.", total, by_label)
        if new_ready:
            names = ", ".join(f"{l} ({n})" for l, n in new_ready.items())
            return RetrainDecision(True, f"{total} confident samples buffered, including new classes ready to learn: {names}.", total, by_label)
        if total >= 2 * s.retrain_min_samples:
            return RetrainDecision(True, f"{total} confident samples buffered for existing classes; refreshing the model.", total, by_label)
        return RetrainDecision(False, f"{total} samples buffered but no new class has {s.retrain_min_per_class} yet.", total, by_label)

    # ------------------------------------------------------------- reporting
    def template_summary(self, stats: dict[str, Any], clusters: list[dict[str, Any]], decision: RetrainDecision) -> str:
        n = stats["flows_processed"]
        r = stats["routes"]
        lines = [
            f"Since the last report, {n} flows were processed by model {stats['model_version']}: "
            f"{r.get('log_stop', 0)} benign, {r.get('respond', 0)} known attacks sent straight to response, "
            f"and {r.get('investigate', 0)} unknown or low-confidence flows investigated."
        ]
        if stats["investigated"]:
            lines.append(
                f"The Investigator auto-labelled {sum(stats['auto_labels'].values())} flows and sent "
                f"{stats['sent_to_human_review']} to human review."
            )
        if clusters:
            lines.append(f"{len(clusters)} new attack cluster(s) detected:")
            for c in clusters:
                lines.append(
                    f"  - Cluster {c['cluster']}: {c['flows']} flows resembling {c['label']}, mostly targeting "
                    f"port {c['top_port']}, from {c['sources']} source(s)."
                )
        else:
            lines.append("No new attack clusters were detected.")
        if stats["response_outcomes"]:
            lines.append("Responses: " + ", ".join(f"{k} x{v}" for k, v in stats["response_outcomes"].items()) + ".")
        lines.append(f"{stats['pending_approvals']} action(s) await approval and {stats['pending_reviews']} flow(s) await human review.")
        lines.append(f"Retraining: {'triggered' if decision.trigger else 'not triggered'}. {decision.reason}")
        return "\n".join(lines)

    def run_once(self, allow_retrain: bool = True) -> Report:
        since = int(self.sv.kv.get(_KV_CURSOR, "0") or 0)
        stats, clusters, last_id = self.collect_stats(since)
        decision = self.decide_retrain()
        summary = self.template_summary(stats, clusters, decision)
        narrative = self.sv.reasoner.narrate(
            _NARRATOR_SYSTEM, "Statistics (JSON):\n" + json.dumps({"stats": stats, "clusters": clusters, "retraining": asdict(decision)})
        )
        if narrative:
            summary = narrative + "\n\n---\n" + summary
        report = Report(created_at=now_iso(), stats=stats, summary=summary, decision=decision, clusters=clusters)

        if decision.trigger and allow_retrain:
            report.retrain = self.trigger_retrain()
            summary += f"\nRetraining result: {report.retrain.reason}"
            if report.retrain.accepted:
                summary += (f" New model {report.retrain.version} (from {report.retrain.parent}); "
                            f"known-class macro-F1 {report.retrain.old_macro_f1} -> {report.retrain.new_macro_f1}; "
                            f"new classes: {report.retrain.new_classes or 'none'}.")
            report.summary = summary

        full_stats = {**stats, "clusters": clusters, "retrain_decision": asdict(decision),
                      "retrain_result": asdict(report.retrain) if report.retrain else None}
        report.report_id = self.sv.reports.add(report.summary, full_stats, bool(report.retrain and report.retrain.accepted))
        out_dir = Path(self.sv.settings.reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"report_{report.report_id:04d}.md"
        path.write_text(f"# Aegis-IDS incident report {report.report_id}\n\n_{report.created_at}_\n\n{report.summary}\n\n"
                        f"## Statistics\n\n```json\n{json.dumps(full_stats, indent=2)}\n```\n", encoding="utf-8")
        report.path = str(path)
        self.sv.kv.set(_KV_CURSOR, str(last_id))
        self.sv.audit.log(self.name, "report_generated", decision=f"report {report.report_id}",
                          reasoning=decision.reason, data={"report_id": report.report_id, "retrain": decision.trigger})
        self.sv.kv.set(_KV_CURSOR, str(self.sv.audit.max_id()))
        return report

    # --------------------------------------------------------------- retrain
    def trigger_retrain(self) -> RetrainResult:
        """Tool: clone the active model, retrain with the buffered samples, validate, swap."""
        s = self.sv.settings
        pending = self.sv.retrain_queue.fetch_pending()
        samples = [{"flow_id": p.flow_id, "label": p.label, "features": p.features} for p in pending]
        result = retrain_with_samples(self.sv.registry, samples, min_per_class=s.retrain_min_per_class,
                                      max_f1_drop=s.retrain_max_f1_drop)
        if result.accepted:
            used = set(result.used_flow_ids)
            self.sv.retrain_queue.mark_consumed([p.id for p in pending if p.flow_id in used])
        self.sv.audit.log(
            self.name, "model_retrained" if result.accepted else "retrain_rejected",
            decision=result.version or "kept " + str(result.parent), reasoning=result.reason,
            data={k: v for k, v in asdict(result).items() if k != "used_flow_ids"},
        )
        return result
