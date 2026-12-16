"""IP classification shared by threat intel, the firewall builder and the Responder."""
from __future__ import annotations

import ipaddress
from typing import Literal

IPKind = Literal["external", "internal", "special"]

_RFC1918 = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
# RFC 5737 documentation ranges (used as stand-in public addresses by the demo data).
TEST_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]


def parse_ip(ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    try:
        return ipaddress.ip_address(str(ip).strip())
    except ValueError as exc:
        raise ValueError(f"Invalid IP address: {ip!r}") from exc


def in_test_net(net: ipaddress.IPv4Network | ipaddress.IPv4Address) -> bool:
    if isinstance(net, ipaddress.IPv4Address):
        return any(net in t for t in TEST_NETS)
    return any(net.subnet_of(t) for t in TEST_NETS)


def classify_ip(ip: str, allow_test_nets: bool = False) -> IPKind:
    """external = routable public host, internal = RFC 1918, special = everything else
    (loopback, link-local, multicast, reserved, documentation ranges unless allowed)."""
    addr = parse_ip(ip)
    if isinstance(addr, ipaddress.IPv4Address):
        if any(addr in n for n in _RFC1918):
            return "internal"
        if in_test_net(addr):
            return "external" if allow_test_nets else "special"
    if addr.is_global and not addr.is_multicast:
        return "external"
    return "special"
