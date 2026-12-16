"""Convert agent-recommended actions into validated iptables rule structures.

Rules are built as argv lists (never shell strings). Applying them is a separate,
explicitly gated step: ``apply_rule`` only invokes iptables when dry-run is off.
"""
from __future__ import annotations

import ipaddress
import re
import shlex
import subprocess
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

from agents.tools.netutil import in_test_net
from config.settings import Settings, get_settings

_COMMENT_RE = re.compile(r"^[A-Za-z0-9 _.:\-]{0,64}$")
_SUPPORTED_ACTION_TYPES = {"BLOCK_IP", "DROP_IP"}


class FirewallValidationError(ValueError):
    """Raised when an action cannot be safely converted to a rule."""


def _network_of(value: str) -> ipaddress.IPv4Network:
    try:
        net = ipaddress.ip_network(str(value).strip(), strict=True)
    except ValueError as exc:
        raise FirewallValidationError(f"Invalid IP/CIDR: {value!r}") from exc
    if not isinstance(net, ipaddress.IPv4Network):
        raise FirewallValidationError("Only IPv4 is supported (iptables, not ip6tables).")
    return net


class FirewallRule(BaseModel):
    table: Literal["filter"] = "filter"
    chain: Literal["INPUT", "OUTPUT", "FORWARD"] = "INPUT"
    action: Literal["DROP", "REJECT"] = "DROP"
    # The address to block: matched as source (-s) on INPUT/FORWARD, destination (-d) on OUTPUT.
    src: str
    protocol: Optional[Literal["tcp", "udp", "icmp"]] = None
    dst_port: Optional[int] = Field(default=None, ge=1, le=65535)
    comment: str = ""
    ttl_seconds: Optional[int] = Field(default=None, gt=0, le=7 * 24 * 3600)

    @field_validator("src")
    @classmethod
    def _validate_src(cls, v: str, info: ValidationInfo) -> str:
        net = _network_of(v)
        s: Settings = (info.context or {}).get("settings") or get_settings()
        if net.prefixlen < s.firewall_min_prefix:
            raise FirewallValidationError(f"Refusing to block {net}: broader than /{s.firewall_min_prefix}.")
        test_net_ok = s.firewall_allow_test_nets and in_test_net(net)
        special = (not net.is_global or net.is_multicast or net.is_reserved or net.is_loopback
                   or net.is_link_local or net.is_unspecified)
        if special and not test_net_ok:
            raise FirewallValidationError(f"Refusing to block non-public range {net} (private/loopback/reserved).")
        for entry in s.firewall_allowlist:
            protected = ipaddress.ip_network(entry, strict=False)
            if isinstance(protected, ipaddress.IPv4Network) and net.overlaps(protected):
                raise FirewallValidationError(f"{net} overlaps allowlisted {protected}.")
        return str(net.network_address) if net.prefixlen == 32 else str(net)

    @field_validator("comment")
    @classmethod
    def _validate_comment(cls, v: str) -> str:
        if not _COMMENT_RE.match(v):
            raise FirewallValidationError("Comment has unsafe characters or is too long.")
        return v

    def model_post_init(self, __context: Any) -> None:
        if self.dst_port is not None and self.protocol not in ("tcp", "udp"):
            raise FirewallValidationError("dst_port requires protocol tcp or udp.")

    def to_argv(self, op: Literal["-A", "-D"] = "-A") -> list[str]:
        argv = ["iptables", op, self.chain, "-d" if self.chain == "OUTPUT" else "-s", self.src]
        if self.protocol:
            argv += ["-p", self.protocol]
            if self.dst_port is not None:
                argv += ["--dport", str(self.dst_port)]
        if self.comment:
            argv += ["-m", "comment", "--comment", self.comment]
        return argv + ["-j", self.action]

    def to_command(self, op: Literal["-A", "-D"] = "-A") -> str:
        return shlex.join(self.to_argv(op))

    def to_structured(self, dry_run: bool | None = None) -> dict[str, Any]:
        """JSON payload for the approval UI / executor."""
        dry = get_settings().firewall_dry_run if dry_run is None else dry_run
        return {
            "rule": self.model_dump(exclude_none=True),
            "apply": self.to_argv("-A"),
            "rollback": self.to_argv("-D"),
            "command": self.to_command("-A"),
            "dry_run": dry,
        }


def draft_firewall_rule(action: dict[str, Any], settings: Settings | None = None) -> FirewallRule:
    """Agent tool: convert one raw action, e.g.
    {"type": "BLOCK_IP", "target": "198.51.100.23", "direction": "inbound"}.
    """
    atype = str(action.get("type", "")).upper()
    if atype not in _SUPPORTED_ACTION_TYPES:
        raise FirewallValidationError(f"Unsupported action type: {atype!r}")
    target = action.get("target") or action.get("src_ip")
    if not target:
        raise FirewallValidationError("Action is missing 'target'.")
    chain = "OUTPUT" if str(action.get("direction", "inbound")).lower() == "outbound" else "INPUT"
    try:
        return FirewallRule.model_validate(
            {
                "src": str(target), "chain": chain, "protocol": action.get("protocol"),
                "dst_port": action.get("dst_port"), "comment": str(action.get("comment", "aegis-ids")),
                "ttl_seconds": action.get("ttl_seconds"),
            },
            context={"settings": settings or get_settings()},
        )
    except ValidationError as exc:
        for err in exc.errors():  # surface our domain error when a validator raised it
            ctx_err = err.get("ctx", {}).get("error")
            if isinstance(ctx_err, FirewallValidationError):
                raise ctx_err from exc
        raise FirewallValidationError(str(exc)) from exc


build_block_rule = draft_firewall_rule  # backwards-compatible name


def actions_to_rules(
    actions: list[dict[str, Any]], settings: Settings | None = None
) -> tuple[list[FirewallRule], list[dict[str, str]]]:
    """Batch convert; invalid actions are reported, never silently dropped."""
    rules: list[FirewallRule] = []
    errors: list[dict[str, str]] = []
    for a in actions:
        try:
            rules.append(draft_firewall_rule(a, settings))
        except FirewallValidationError as exc:
            errors.append({"action": str(a), "error": str(exc)})
    return rules, errors


def apply_rule(rule: FirewallRule, dry_run: bool | None = None) -> tuple[str, str]:
    """Apply a rule. Returns (status, detail) with status DRY_RUN, APPLIED or FAILED.

    With dry-run on (the default) nothing is executed. With it off, iptables is invoked
    with an argv list and no shell; that needs root on the host being protected.
    """
    dry = get_settings().firewall_dry_run if dry_run is None else dry_run
    if dry:
        return "DRY_RUN", rule.to_command()
    try:
        subprocess.run(rule.to_argv("-A"), check=True, capture_output=True, timeout=10)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as exc:
        return "FAILED", f"{type(exc).__name__}: {exc}"
    return "APPLIED", rule.to_command()


def firewall_rule_json_schema() -> dict[str, Any]:
    return FirewallRule.model_json_schema()
