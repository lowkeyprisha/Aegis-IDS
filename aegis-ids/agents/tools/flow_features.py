"""Feature summarisation: raw flow metrics -> observation tags + plain-language text.

Numbers embed poorly, so the Investigator first turns a flow into qualitative
observations ("very long-lived connection", "tiny forward payloads"). The same tag
vocabulary is used to write the knowledge-base profiles, which is what makes retrieval
and indicator matching line up.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Deque

from pydantic import BaseModel

from agents.tools.netutil import classify_ip

# tag -> phrase used both in flow summaries and in knowledge-base profile documents
TAG_PHRASES: dict[str, str] = {
    "ephemeral": "extremely short-lived connection lasting under ten milliseconds",
    "short": "short connection under one second",
    "medium": "medium-duration connection of a few seconds",
    "long_lived": "very long-lived connection kept open for more than thirty seconds",
    "slow_trickle": "very low bytes per second, data trickled slowly",
    "high_packet_rate": "very high packet rate, flood-like burst",
    "probe_like": "almost no packets and no payload exchanged, probe-like",
    "tiny_fwd_payload": "tiny near-empty forward payloads",
    "large_response": "response much larger than the request",
    "large_request": "large request payloads sent to the server",
    "small_symmetric_payloads": "small similar-sized payloads in both directions",
    "syn_no_handshake": "SYN sent with no completed handshake",
    "reset": "connection reset with RST",
    "no_fin": "connection never closed gracefully, no FIN",
    "graceful_close": "connection closed gracefully with FIN",
    "http": "HTTP or HTTPS web service port",
    "ssh": "SSH remote login service port 22",
    "ftp": "FTP file transfer login service port 21",
    "dns": "DNS name lookup on port 53",
    "mail": "mail service port",
    "auth_service": "authentication login service",
    "uncommon_port": "uncommon non-standard destination port",
    "regular_beacon": "packets sent at regular fixed intervals, periodic beaconing",
    "long_idle": "long idle gaps between packets",
    "port_sweep": "same source contacted many distinct destination ports, port sweep",
    "high_conn_rate": "same source opened a very high number of connections in the last minute",
    "repeated_same_service": "same source repeatedly connecting to the same service",
    "many_sources_same_target": "many different sources hitting the same target service, distributed",
    "low_conn_rate": "source opened only a few connections, low connection rate",
    "outbound_from_internal": "internal host connecting outbound to an external address",
    "inbound_from_external": "external source connecting inbound to an internal server",
}

_SERVICES = {80: "http", 443: "http", 8443: "http", 22: "ssh", 21: "ftp", 53: "dns", 25: "mail", 587: "mail", 110: "mail", 143: "mail"}
_AUTH_PORTS = {21, 22, 23, 3389, 5900}
_WELL_KNOWN = set(_SERVICES) | _AUTH_PORTS | {123, 137, 138, 139, 445, 993, 995, 3306, 5432}


class FlowSummary(BaseModel):
    text: str
    tags: list[str]
    key_metrics: dict[str, float]


class FlowContextTracker:
    """Sliding-window statistics per source and per target service.

    A single flow cannot show a port sweep or a brute-force burst; those only appear
    across flows. Triage feeds every flow through this tracker and attaches the result.
    """

    def __init__(self, window_seconds: float = 60.0, max_entries: int = 5000) -> None:
        self.window = window_seconds
        self._by_src: dict[str, Deque[tuple[float, str, int]]] = defaultdict(lambda: deque(maxlen=max_entries))
        self._by_dst: dict[tuple[str, int], Deque[tuple[float, str]]] = defaultdict(lambda: deque(maxlen=max_entries))

    def observe(self, timestamp: float, src_ip: str, dst_ip: str, dst_port: int) -> dict[str, int]:
        src_q = self._by_src[src_ip]
        dst_q = self._by_dst[(dst_ip, dst_port)]
        src_q.append((timestamp, dst_ip, dst_port))
        dst_q.append((timestamp, src_ip))
        cutoff = timestamp - self.window
        while src_q and src_q[0][0] < cutoff:
            src_q.popleft()
        while dst_q and dst_q[0][0] < cutoff:
            dst_q.popleft()
        return {
            "src_conn_count": len(src_q),
            "src_distinct_dst_ports": len({p for _, _, p in src_q}),
            "src_same_service_count": sum(1 for _, d, p in src_q if d == dst_ip and p == dst_port),
            "dst_distinct_sources": len({s for _, s in dst_q}),
        }


def get_flow_features(
    metrics: dict[str, Any],
    meta: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
    allow_test_nets: bool = False,
) -> FlowSummary:
    """Agent tool: summarise one flow as tags and plain language."""
    meta, context = meta or {}, context or {}
    g = lambda k: float(metrics.get(k, 0.0) or 0.0)  # noqa: E731
    dur_s = g("Flow Duration") / 1e6
    fwd, bwd = g("Total Fwd Packets"), g("Total Backward Packets")
    pkts = fwd + bwd
    fbytes, bbytes = g("Total Length of Fwd Packets"), g("Total Length of Bwd Packets")
    flen, blen = g("Fwd Packet Length Mean"), g("Bwd Packet Length Mean")
    bps, pps = g("Flow Bytes/s"), g("Flow Packets/s")
    iat_mean, iat_std = g("Flow IAT Mean"), g("Flow IAT Std")
    port = int(meta.get("dst_port", g("Destination Port")))
    tags: list[str] = []

    tags.append("ephemeral" if dur_s < 0.01 else "short" if dur_s < 1 else "medium" if dur_s < 30 else "long_lived")
    if dur_s >= 5 and bps < 300:
        tags.append("slow_trickle")
    if pkts >= 4 and pps > 2000:
        tags.append("high_packet_rate")
    if pkts <= 3 and fbytes + bbytes < 100:
        tags.append("probe_like")
    if fwd >= 3 and flen < 20:
        tags.append("tiny_fwd_payload")
    if bbytes > 3 * max(fbytes, 1) and bbytes > 1000:
        tags.append("large_response")
    if flen > 300:
        tags.append("large_request")
    if 10 < flen < 150 and 10 < blen < 150:
        tags.append("small_symmetric_payloads")
    if g("SYN Flag Count") > 0 and g("FIN Flag Count") == 0 and pkts <= 3:
        tags.append("syn_no_handshake")
    if g("RST Flag Count") > 0:
        tags.append("reset")
    if pkts >= 4:
        tags.append("graceful_close" if g("FIN Flag Count") > 0 else "no_fin")
    service = _SERVICES.get(port)
    if service:
        tags.append(service)
    if port in _AUTH_PORTS:
        tags.append("auth_service")
    if port not in _WELL_KNOWN:
        tags.append("uncommon_port")
    if pkts >= 4 and dur_s >= 1 and iat_mean > 0 and iat_std / iat_mean < 0.15:
        tags.append("regular_beacon")
    if g("Idle Mean") > 5e6:
        tags.append("long_idle")

    conn = int(context.get("src_conn_count", 0))
    ports = int(context.get("src_distinct_dst_ports", 0))
    same = int(context.get("src_same_service_count", 0))
    sources = int(context.get("dst_distinct_sources", 0))
    if context:
        if ports >= 15:
            tags.append("port_sweep")
        if conn >= 30:
            tags.append("high_conn_rate")
        elif conn <= 5:
            tags.append("low_conn_rate")
        if same >= 10:
            tags.append("repeated_same_service")
        if sources >= 15:
            tags.append("many_sources_same_target")

    src, dst = meta.get("src_ip"), meta.get("dst_ip")
    if src and dst:
        try:
            ks, kd = classify_ip(src, allow_test_nets), classify_ip(dst, allow_test_nets)
            if ks == "internal" and kd == "external":
                tags.append("outbound_from_internal")
            elif ks == "external" and kd == "internal":
                tags.append("inbound_from_external")
        except ValueError:
            pass

    parts = [f"Network flow to destination port {port} over {meta.get('protocol', 'tcp')}"]
    parts += [TAG_PHRASES[t] for t in tags]
    text = "; ".join(parts) + "."
    key = {
        "duration_s": round(dur_s, 6), "fwd_packets": fwd, "bwd_packets": bwd,
        "fwd_bytes": round(fbytes, 1), "bwd_bytes": round(bbytes, 1),
        "bytes_per_s": round(bps, 2), "packets_per_s": round(pps, 2), "dst_port": float(port),
        "src_conn_count_60s": float(conn), "src_distinct_ports_60s": float(ports),
        "src_same_service_60s": float(same), "dst_distinct_sources_60s": float(sources),
    }
    return FlowSummary(text=text, tags=tags, key_metrics=key)
