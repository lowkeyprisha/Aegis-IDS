"""Agent 2 - Investigator: reason about flows the classifier could not place.

Steps: summarise the flow in plain language -> retrieve similar attack-family profiles
(RAG) -> let the reasoner pick a family -> record the decision with one of two tools,
``auto_label`` or ``queue_for_human_review``. The reasoner's answer is not trusted
blindly: code-level guardrails can downgrade an auto-label to human review.
"""
from __future__ import annotations

import time

from agents.base import record
from agents.llm import InvestigationCase, ReasonerDecision
from agents.services import Services
from agents.state import AgentState
from agents.tools.flow_features import get_flow_features
from agents.tools.rag_store import KB_LABELS, RetrievedRule
from ml.schema import NORMAL, family_of, is_malicious


class InvestigatorAgent:
    name = "investigator"

    def __init__(self, services: Services) -> None:
        self.sv = services

    def run(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        s = self.sv.settings
        summary = get_flow_features(state.raw_flow_metrics, state.flow_meta, state.flow_context,
                                    allow_test_nets=s.firewall_allow_test_nets)
        candidates = self.sv.kb.query(summary.text, k=s.rag_top_k)
        top_similarity = candidates[0].score if candidates else 0.0
        case = InvestigationCase(
            flow_id=state.flow_id, summary=summary.text, tags=summary.tags, key_metrics=summary.key_metrics,
            l1_prediction=state.l1_prediction, l1_confidence=state.l1_confidence,
            l1_closed_set_label=state.l1_closed_set_label, candidates=candidates,
            allowed_labels=KB_LABELS, auto_label_threshold=s.auto_label_min_confidence,
        )
        decision = self._guard(self.sv.reasoner.decide(case), candidates, top_similarity)
        state = state.with_updates(
            flow_summary=summary.text, similarity_score=top_similarity,
            retrieved_context=[{"id": c.id, "label": c.label, "name": c.name, "score": c.score} for c in candidates],
        ).add_note(f"[{decision.source}] {decision.reasoning}")

        if decision.tool == "auto_label" and decision.label:
            state = self.auto_label(state, decision)
        else:
            state = self.queue_for_human_review(state, decision, candidates)
        return state.add_timing("investigator", (time.perf_counter() - t0) * 1000)

    # ------------------------------------------------------------ guardrails
    def _guard(self, d: ReasonerDecision, candidates: list[RetrievedRule], top_similarity: float) -> ReasonerDecision:
        """Downgrade an auto-label that is not sufficiently supported."""
        if d.tool != "auto_label":
            return d
        s = self.sv.settings
        problem = None
        if d.label not in KB_LABELS:
            problem = f"label {d.label!r} is not in the knowledge base"
        elif d.label not in {c.label for c in candidates}:
            problem = f"label {d.label} is not among the retrieved profiles"
        elif d.confidence < s.auto_label_min_confidence:
            problem = f"confidence {d.confidence:.2f} is below {s.auto_label_min_confidence:.2f}"
        elif top_similarity < s.rag_min_similarity:
            problem = f"retrieval similarity {top_similarity:.2f} is below {s.rag_min_similarity:.2f}"
        if problem is None:
            return d
        return d.model_copy(update={
            "tool": "queue_for_human_review",
            "reasoning": f"Guardrail: {problem}. Original reasoning: {d.reasoning}",
            "candidate_labels": d.candidate_labels or ([d.label] if d.label else []),
        })

    # ----------------------------------------------------------------- tools
    def auto_label(self, state: AgentState, d: ReasonerDecision) -> AgentState:
        """Tool: accept the label, buffer the sample for retraining, route onward."""
        assert d.label is not None
        malicious = is_malicious(d.label)
        # Keep the specific known class when the classifier already leaned to that family.
        closed = state.l1_closed_set_label
        retrain_label = closed if closed and state.l1_prediction != "UNKNOWN" and family_of(closed) == d.label else d.label
        queued = self.sv.retrain_queue.enqueue(state.flow_id, retrain_label, d.confidence,
                                               dict(state.raw_flow_metrics), source=f"investigator:{d.source}")
        state = state.with_updates(
            suggested_label=d.label, label_confidence=d.confidence,
            route="respond" if malicious else "done",
            execution_status="PENDING" if malicious else "LOGGED",
        )
        return record(
            state, self.sv, self.name, "auto_label", decision=d.label, confidence=d.confidence,
            reasoning=d.reasoning,
            data={"label": d.label, "malicious": malicious, "queued_for_retraining": queued,
                  "retrain_label": retrain_label, "similarity": state.similarity_score,
                  "l1_prediction": state.l1_prediction, "reasoner": d.source, **state.flow_meta},
        )

    def queue_for_human_review(self, state: AgentState, d: ReasonerDecision, candidates: list[RetrievedRule]) -> AgentState:
        """Tool: hand the flow to a human analyst with everything gathered so far."""
        ranked = [{"label": c.label, "name": c.name, "score": c.score} for c in candidates]
        self.sv.review_queue.add(
            state.flow_id, dict(state.raw_flow_metrics), dict(state.flow_meta),
            state.flow_summary or "", ranked, d.reasoning, context=dict(state.flow_context),
        )
        state = state.with_updates(route="human_review", human_approval_required=True,
                                   execution_status="AWAITING_HUMAN_REVIEW")
        return record(
            state, self.sv, self.name, "queue_for_human_review",
            decision="human_review", confidence=d.confidence, reasoning=d.reasoning,
            data={"candidate_labels": d.candidate_labels, "similarity": state.similarity_score,
                  "l1_prediction": state.l1_prediction, "reasoner": d.source, **state.flow_meta},
        )
