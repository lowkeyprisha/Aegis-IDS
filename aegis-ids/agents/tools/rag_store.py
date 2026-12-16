"""Local ChromaDB knowledge base of attack-family behavioural profiles.

Profiles follow the attack families of Paper 2 (DoS-type floods, slow-rate attacks,
web attacks, port scans, benign) plus brute force and botnet C2. Each profile lists the
observation tags that indicate it and the tags that contradict it; the profile document
that gets embedded is generated from those tags, so flow summaries and profiles share
one vocabulary.
"""
from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field

from agents.tools.embeddings import Embedder, make_embedder
from agents.tools.flow_features import TAG_PHRASES
from config.settings import get_settings

logger = logging.getLogger(__name__)


class AttackProfile(BaseModel):
    id: str
    label: str  # family label written to suggested_label, e.g. SLOW_RATE_DOS or NORMAL
    name: str
    severity: str
    description: str
    # Each inner list is an any-of group; a profile is fully matched when every group hits.
    signals: list[list[str]]
    contradictions: list[str] = Field(default_factory=list)
    recommended_response: str

    def document(self) -> str:
        phrases = [" or ".join(TAG_PHRASES[t] for t in group) for group in self.signals]
        return (
            f"{self.name}. {self.description} Indicators: {'; '.join(phrases)}. "
            f"Response: {self.recommended_response}"
        )


class RetrievedRule(BaseModel):
    id: str
    label: str
    name: str
    severity: str
    score: float = Field(description="Cosine similarity, higher is closer (max 1.0)")
    document: str
    recommended_response: str
    signals: list[list[str]] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)


ATTACK_PROFILES: list[AttackProfile] = [
    AttackProfile(
        id="dos-flood", label="DOS_FLOOD", name="DoS / DDoS flood (Hulk, GoldenEye, HTTP flood)", severity="High",
        description="Volumetric denial of service: one or many sources overwhelm a web server with a "
        "very high rate of requests so legitimate users cannot connect.",
        signals=[["http"], ["high_conn_rate", "many_sources_same_target"], ["short", "medium"],
                 ["inbound_from_external"], ["repeated_same_service"]],
        contradictions=["long_lived", "slow_trickle", "port_sweep", "probe_like", "low_conn_rate", "auth_service"],
        recommended_response="Rate-limit and block offending sources; enable upstream DDoS filtering.",
    ),
    AttackProfile(
        id="slow-rate-dos", label="SLOW_RATE_DOS", name="Slow-rate DoS (Slowloris, SlowHTTPTest)", severity="High",
        description="Low-bandwidth denial of service that holds many web connections open by sending "
        "partial requests very slowly, exhausting the server's connection pool.",
        signals=[["http"], ["long_lived"], ["slow_trickle"], ["tiny_fwd_payload", "small_symmetric_payloads", "long_idle"],
                 ["no_fin"]],
        contradictions=["large_response", "high_packet_rate", "port_sweep", "probe_like", "graceful_close", "outbound_from_internal"],
        recommended_response="Block the source; lower server header and keep-alive timeouts.",
    ),
    AttackProfile(
        id="portscan", label="PORTSCAN", name="Port scanning / reconnaissance", severity="Medium",
        description="Reconnaissance in which one source probes many destination ports to discover "
        "open services, usually with bare SYN packets.",
        signals=[["probe_like"], ["ephemeral", "short"], ["syn_no_handshake", "reset"], ["port_sweep"]],
        contradictions=["long_lived", "large_response", "large_request", "graceful_close"],
        recommended_response="Temporarily block the source; review which services are exposed.",
    ),
    AttackProfile(
        id="brute-force", label="BRUTE_FORCE", name="Credential brute force (SSH-Patator, FTP-Patator)", severity="Medium",
        description="Repeated login attempts against an authentication service to guess credentials: "
        "many similar short sessions from one source to the same service.",
        signals=[["auth_service"], ["repeated_same_service"], ["small_symmetric_payloads", "tiny_fwd_payload"],
                 ["medium", "short"], ["high_conn_rate", "inbound_from_external"]],
        contradictions=["port_sweep", "long_lived", "http", "probe_like", "low_conn_rate", "large_response"],
        recommended_response="Block the source; enforce key-based auth, lockouts and fail2ban.",
    ),
    AttackProfile(
        id="web-attack", label="WEB_ATTACK", name="Web application attack (login brute force, XSS, SQL injection)", severity="High",
        description="Application-layer attack on a web server: repeated crafted requests carrying "
        "large or unusual payloads against the same endpoint.",
        signals=[["http"], ["large_request"], ["repeated_same_service"], ["medium"], ["inbound_from_external"]],
        contradictions=["probe_like", "slow_trickle", "port_sweep", "large_response", "low_conn_rate", "auth_service"],
        recommended_response="Block the source; enable WAF rules and review application logs.",
    ),
    AttackProfile(
        id="botnet-c2", label="BOTNET_C2", name="Botnet command-and-control beaconing", severity="Critical",
        description="A compromised internal host checking in with an external command-and-control "
        "server at regular intervals with small payloads on an unusual port.",
        signals=[["uncommon_port"], ["regular_beacon"], ["outbound_from_internal"], ["small_symmetric_payloads"]],
        contradictions=["port_sweep", "large_response", "probe_like", "http", "inbound_from_external"],
        recommended_response="Isolate the internal host, block the C2 destination, escalate to an analyst.",
    ),
    AttackProfile(
        id="normal-web", label="NORMAL", name="Benign web browsing", severity="Low",
        description="Ordinary client traffic to web servers: completed sessions where the server "
        "returns more data than the client sent.",
        signals=[["http"], ["large_response"], ["graceful_close"], ["low_conn_rate"], ["short", "medium", "long_lived"]],
        contradictions=["port_sweep", "high_conn_rate", "slow_trickle", "syn_no_handshake", "regular_beacon",
                        "many_sources_same_target", "tiny_fwd_payload"],
        recommended_response="No action.",
    ),
    AttackProfile(
        id="normal-dns", label="NORMAL", name="Benign DNS lookup", severity="Low",
        description="A single short name-resolution exchange of one or two small packets.",
        signals=[["dns"], ["ephemeral", "short"], ["low_conn_rate"]],
        contradictions=["port_sweep", "high_conn_rate", "syn_no_handshake", "long_lived"],
        recommended_response="No action.",
    ),
    AttackProfile(
        id="normal-interactive", label="NORMAL", name="Benign interactive or mail session", severity="Low",
        description="A legitimate login, file transfer or mail session: one sustained connection "
        "from a source that is not hammering the service.",
        signals=[["auth_service", "mail"], ["graceful_close"], ["low_conn_rate"], ["medium", "long_lived"]],
        contradictions=["port_sweep", "high_conn_rate", "repeated_same_service", "syn_no_handshake", "probe_like"],
        recommended_response="No action.",
    ),
]

KB_LABELS: list[str] = sorted({p.label for p in ATTACK_PROFILES})


def profile_for_label(label: str) -> AttackProfile | None:
    for p in ATTACK_PROFILES:
        if p.label == label:
            return p
    return None


class AttackKnowledgeBase:
    def __init__(
        self,
        persist_dir: str | None = None,
        embedder: Embedder | None = None,
        collection_name: str | None = None,
        client: Any = None,
    ) -> None:
        settings = get_settings()
        self.embedder: Embedder = embedder or make_embedder(settings.embedding_backend, settings.embedding_model)
        self.client = client or chromadb.PersistentClient(
            path=persist_dir or settings.chroma_persist_dir, settings=ChromaSettings(anonymized_telemetry=False)
        )
        # One collection per embedder: vectors from different embedders are not comparable.
        name = collection_name or f"attack_profiles_{self.embedder.name}"
        # Embeddings are computed by self.embedder, so Chroma needs no embedding function.
        self.collection = self.client.get_or_create_collection(
            name=name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        self._profiles: dict[str, AttackProfile] = {}

    def seed(self, profiles: list[AttackProfile] | None = None) -> int:
        """Idempotently upsert attack profiles. Returns the number upserted."""
        profiles = profiles or ATTACK_PROFILES
        docs = [p.document() for p in profiles]
        self.collection.upsert(
            ids=[p.id for p in profiles],
            documents=docs,
            embeddings=self.embedder.embed(docs),
            metadatas=[
                {"label": p.label, "name": p.name, "severity": p.severity,
                 "recommended_response": p.recommended_response}
                for p in profiles
            ],
        )
        self._profiles.update({p.id: p for p in profiles})
        return len(profiles)

    def count(self) -> int:
        return int(self.collection.count())

    def query(self, text: str, k: int = 3) -> list[RetrievedRule]:
        if not text.strip():
            raise ValueError("Query text must be non-empty.")
        if self.count() == 0 or not self._profiles:
            self.seed()
        res = self.collection.query(
            query_embeddings=self.embedder.embed([text]),
            n_results=max(1, min(k, self.count())),
            include=["documents", "metadatas", "distances"],
        )
        out: list[RetrievedRule] = []
        for id_, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            prof = self._profiles.get(id_)
            out.append(RetrievedRule(
                id=id_, label=str(meta["label"]), name=str(meta["name"]), severity=str(meta["severity"]),
                score=round(max(-1.0, min(1.0, 1.0 - float(dist))), 4), document=doc,
                recommended_response=str(meta["recommended_response"]),
                signals=prof.signals if prof else [], contradictions=prof.contradictions if prof else [],
            ))
        return out


def search_attack_knowledge(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Agent-facing tool: JSON-serialisable top-k matching attack profiles."""
    return [r.model_dump() for r in AttackKnowledgeBase().query(query, k=k)]
