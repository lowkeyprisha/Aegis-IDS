"""IP reputation lookup.

``SimulatedProvider`` is deterministic and offline (scores are derived from a hash, so
they mean nothing about a real address). ``AbuseIPDBProvider`` queries the real
AbuseIPDB v2 API when ``ABUSEIPDB_API_KEY`` is set.
"""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from agents.tools.netutil import classify_ip, parse_ip

RiskLevel = Literal["internal", "low", "medium", "high", "critical"]

_COUNTRIES = ["US", "CN", "RU", "DE", "BR", "IN", "NL", "FR", "KR", "VN", "GB", "UA"]
_ASNS = [
    (64496, "EXAMPLE-HOSTING-1"), (64497, "EXAMPLE-CLOUD-2"), (64498, "EXAMPLE-ISP-3"),
    (64499, "EXAMPLE-VPS-4"), (64500, "EXAMPLE-TELECOM-5"), (64501, "EXAMPLE-DC-6"),
]  # ASNs reserved for documentation (RFC 5398)
# Fixed demo entries on RFC 5737 documentation addresses, so scenarios are reproducible.
DEMO_BAD_IPS: dict[str, tuple[int, list[str]]] = {
    "203.0.113.66": (97, ["botnet_c2"]),
    "203.0.113.67": (93, ["botnet_c2"]),
    "198.51.100.11": (91, ["dos"]),
    "198.51.100.21": (86, ["dos", "slow_rate"]),
    "203.0.113.41": (84, ["dos", "slow_rate"]),
    "203.0.113.61": (88, ["dos"]),
    "198.51.100.23": (15, ["scanner"]),
    "203.0.113.31": (12, []),
    "203.0.113.51": (18, []),
}


class IPReputation(BaseModel):
    ip: str
    threat_score: int = Field(ge=0, le=100)
    risk_level: RiskLevel
    country: str
    asn: int
    as_org: str
    categories: list[str] = Field(default_factory=list)
    is_internal: bool = False
    source: str = "simulated"


class ReputationProvider(Protocol):
    def lookup(self, ip: str) -> IPReputation: ...


def risk_level(score: int) -> RiskLevel:
    if score >= 90:
        return "critical"
    if score >= 70:
        return "high"
    if score >= 40:
        return "medium"
    return "low"


class SimulatedProvider:
    def __init__(self, allow_test_nets: bool = True, known_bad: dict[str, tuple[int, list[str]]] | None = None) -> None:
        self.allow_test_nets = allow_test_nets
        self.known_bad = DEMO_BAD_IPS if known_bad is None else known_bad

    def lookup(self, ip: str) -> IPReputation:
        addr = str(parse_ip(ip))
        if classify_ip(addr, self.allow_test_nets) != "external":
            return IPReputation(ip=addr, threat_score=0, risk_level="internal", country="ZZ",
                                asn=0, as_org="PRIVATE/RESERVED", is_internal=True)
        h = hashlib.sha256(addr.encode()).digest()
        asn, org = _ASNS[h[1] % len(_ASNS)]
        if addr in self.known_bad:
            score, cats = self.known_bad[addr]
        else:
            score, cats = h[0] % 60, []  # stable, mostly benign
        return IPReputation(ip=addr, threat_score=score, risk_level=risk_level(score),
                            country=_COUNTRIES[h[2] % len(_COUNTRIES)], asn=asn, as_org=org, categories=list(cats))


class AbuseIPDBProvider:
    """Real lookups via https://api.abuseipdb.com/api/v2/check (needs an API key)."""

    URL = "https://api.abuseipdb.com/api/v2/check"

    def __init__(self, api_key: str, timeout: float = 8.0, fallback: ReputationProvider | None = None) -> None:
        self.api_key, self.timeout = api_key, timeout
        self.fallback = fallback or SimulatedProvider()

    def lookup(self, ip: str) -> IPReputation:
        addr = str(parse_ip(ip))
        if classify_ip(addr) != "external":
            return self.fallback.lookup(addr)
        query = urllib.parse.urlencode({"ipAddress": addr, "maxAgeInDays": 90})
        req = urllib.request.Request(f"{self.URL}?{query}", headers={"Key": self.api_key, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - fixed https URL
                data = json.loads(resp.read().decode())["data"]
        except Exception:
            return self.fallback.lookup(addr)
        score = int(data.get("abuseConfidenceScore", 0))
        return IPReputation(
            ip=addr, threat_score=score, risk_level=risk_level(score),
            country=str(data.get("countryCode") or "ZZ"), asn=0, as_org=str(data.get("isp") or "unknown"),
            categories=[str(data.get("usageType"))] if data.get("usageType") else [], source="abuseipdb",
        )


def query_threat_intel(ip: str, provider: ReputationProvider | None = None) -> IPReputation:
    """Agent-facing tool. Raises ValueError on malformed IPs."""
    addr = str(parse_ip(ip))
    return (provider or SimulatedProvider()).lookup(addr)
