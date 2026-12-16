"""Orchestration: Triage -> (log & stop | Investigator | Responder) -> Responder -> end.

Built as a LangGraph ``StateGraph`` when langgraph is installed, with an equivalent
plain-Python state machine as fallback. Both use the same node and router functions.
"""
from __future__ import annotations

from typing import Any, Iterable, Iterator, TypedDict

from agents.investigator import InvestigatorAgent
from agents.responder import ResponderAgent
from agents.services import Services
from agents.state import AgentState
from agents.triage import TriageAgent
from ml.schema import FlowRecord


class GraphState(TypedDict):
    state: AgentState


def route_after_triage(gs: GraphState) -> str:
    return {"log_stop": "end", "investigate": "investigator", "respond": "responder"}[gs["state"].route or "log_stop"]


def route_after_investigator(gs: GraphState) -> str:
    return "responder" if gs["state"].route == "respond" else "end"


class AegisPipeline:
    def __init__(self, services: Services, use_langgraph: bool = True) -> None:
        self.sv = services
        self.triage = TriageAgent(services)
        self.investigator = InvestigatorAgent(services)
        self.responder = ResponderAgent(services)
        self.graph: Any = self._build_langgraph() if use_langgraph else None

    # ----------------------------------------------------------------- nodes
    def _triage_node(self, gs: GraphState) -> GraphState:
        return {"state": self.triage.run(gs["state"])}

    def _investigator_node(self, gs: GraphState) -> GraphState:
        return {"state": self.investigator.run(gs["state"])}

    def _responder_node(self, gs: GraphState) -> GraphState:
        return {"state": self.responder.run(gs["state"])}

    def _build_langgraph(self) -> Any:
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError:
            return None
        g = StateGraph(GraphState)
        g.add_node("triage", self._triage_node)
        g.add_node("investigator", self._investigator_node)
        g.add_node("responder", self._responder_node)
        g.add_edge(START, "triage")
        g.add_conditional_edges("triage", route_after_triage,
                                {"end": END, "investigator": "investigator", "responder": "responder"})
        g.add_conditional_edges("investigator", route_after_investigator, {"end": END, "responder": "responder"})
        g.add_edge("responder", END)
        return g.compile()

    # ------------------------------------------------------------------- run
    def process(self, flow: FlowRecord) -> AgentState:
        gs: GraphState = {"state": self.triage.initial_state(flow)}
        if self.graph is not None:
            return self.graph.invoke(gs)["state"]
        gs = self._triage_node(gs)
        nxt = route_after_triage(gs)
        if nxt == "investigator":
            gs = self._investigator_node(gs)
            nxt = route_after_investigator(gs)
        if nxt == "responder":
            gs = self._responder_node(gs)
        return gs["state"]

    def process_many(self, flows: Iterable[FlowRecord]) -> Iterator[AgentState]:
        for flow in flows:
            yield self.process(flow)
