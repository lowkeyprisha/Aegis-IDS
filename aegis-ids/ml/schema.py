"""Feature schema, label taxonomy and flow record shared by every layer.

Feature names follow the CICFlowMeter columns of CIC-IDS2017 / CSE-CIC-IDS2018, so the
same classifier code runs on the bundled synthetic generator and on the real CSVs.
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

FEATURES: list[str] = [
    "Destination Port",
    "Flow Duration",  # microseconds
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "SYN Flag Count",
    "ACK Flag Count",
    "FIN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "Active Mean",
    "Idle Mean",
    "Packet Length Mean",
    "Packet Length Std",
    "Down/Up Ratio",
    "Average Packet Size",
    "act_data_pkt_fwd",
]

NORMAL = "NORMAL"
UNKNOWN = "UNKNOWN"

# Classes the Layer-1 classifier is trained on by default.
KNOWN_CLASSES: list[str] = [
    NORMAL, "DOS_HULK", "DDOS", "DOS_SLOWLORIS", "PORTSCAN", "SSH_PATATOR", "BOTNET",
]
# Held out of training to act as zero-day attacks in the demo and the evaluation.
ZERO_DAY_CLASSES: list[str] = [
    "DOS_SLOWHTTPTEST", "FTP_PATATOR", "DOS_GOLDENEYE", "WEB_BRUTEFORCE",
]

# Attack families (Paper 2's similarity groups, plus brute force and botnet C2).
FAMILIES: list[str] = [
    NORMAL, "DOS_FLOOD", "SLOW_RATE_DOS", "PORTSCAN", "BRUTE_FORCE", "WEB_ATTACK", "BOTNET_C2",
]
CLASS_TO_FAMILY: dict[str, str] = {
    NORMAL: NORMAL,
    "DOS_HULK": "DOS_FLOOD",
    "DDOS": "DOS_FLOOD",
    "DOS_GOLDENEYE": "DOS_FLOOD",
    "DOS_SLOWLORIS": "SLOW_RATE_DOS",
    "DOS_SLOWHTTPTEST": "SLOW_RATE_DOS",
    "PORTSCAN": "PORTSCAN",
    "SSH_PATATOR": "BRUTE_FORCE",
    "FTP_PATATOR": "BRUTE_FORCE",
    "WEB_BRUTEFORCE": "WEB_ATTACK",
    "WEB_XSS": "WEB_ATTACK",
    "WEB_SQLI": "WEB_ATTACK",
    "BOTNET": "BOTNET_C2",
}

# Labels as they appear in the CIC-IDS2017 CSVs -> our class names.
CIC_LABEL_MAP: dict[str, str] = {
    "BENIGN": NORMAL,
    "DoS Hulk": "DOS_HULK",
    "DDoS": "DDOS",
    "DoS slowloris": "DOS_SLOWLORIS",
    "DoS Slowhttptest": "DOS_SLOWHTTPTEST",
    "DoS GoldenEye": "DOS_GOLDENEYE",
    "PortScan": "PORTSCAN",
    "SSH-Patator": "SSH_PATATOR",
    "FTP-Patator": "FTP_PATATOR",
    "Bot": "BOTNET",
    "Web Attack � Brute Force": "WEB_BRUTEFORCE",
    "Web Attack – Brute Force": "WEB_BRUTEFORCE",
    "Web Attack � XSS": "WEB_XSS",
    "Web Attack – XSS": "WEB_XSS",
    "Web Attack � Sql Injection": "WEB_SQLI",
    "Web Attack – Sql Injection": "WEB_SQLI",
    "Infiltration": "INFILTRATION",
    "Heartbleed": "HEARTBLEED",
}


# CSE-CIC-IDS2018 uses abbreviated column names and different label spellings.
CIC2018_COLUMN_MAP: dict[str, str] = {
    "Dst Port": "Destination Port", "Tot Fwd Pkts": "Total Fwd Packets", "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets", "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean", "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s", "SYN Flag Cnt": "SYN Flag Count",
    "ACK Flag Cnt": "ACK Flag Count", "FIN Flag Cnt": "FIN Flag Count", "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count", "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward", "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std", "Pkt Size Avg": "Average Packet Size",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
}
CIC_LABEL_MAP.update({
    "Benign": NORMAL, "DoS attacks-Hulk": "DOS_HULK", "DoS attacks-Slowloris": "DOS_SLOWLORIS",
    "DoS attacks-SlowHTTPTest": "DOS_SLOWHTTPTEST", "DoS attacks-GoldenEye": "DOS_GOLDENEYE",
    "DDOS attack-HOIC": "DDOS", "DDoS attacks-LOIC-HTTP": "DDOS", "DDOS attack-LOIC-UDP": "DDOS",
    "SSH-Bruteforce": "SSH_PATATOR", "FTP-BruteForce": "FTP_PATATOR", "Bot": "BOTNET",
    "Brute Force -Web": "WEB_BRUTEFORCE", "Brute Force -XSS": "WEB_XSS", "SQL Injection": "WEB_SQLI",
    "Infilteration": "INFILTRATION",
})


def family_of(label: str) -> str:
    """Map any class / family / KNOWN_ATTACK_x label to its attack family."""
    label = label.upper().removeprefix("KNOWN_ATTACK_")
    if label in CLASS_TO_FAMILY:
        return CLASS_TO_FAMILY[label]
    return label  # already a family (or an unmapped label, returned unchanged)


def is_malicious(label: str) -> bool:
    return family_of(label) not in (NORMAL, UNKNOWN)


class FlowRecord(BaseModel):
    """One network flow as it enters the pipeline."""

    flow_id: str
    timestamp: float  # seconds; only relative order matters
    src_ip: str
    dst_ip: str
    dst_port: int
    protocol: str = "tcp"
    features: dict[str, float]
    # Ground truth for evaluation only. It is never passed to any agent.
    true_label: Optional[str] = Field(default=None, exclude=True)

    def meta(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "dst_port": self.dst_port,
            "protocol": self.protocol,
        }
