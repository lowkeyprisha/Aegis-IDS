"""Datasets for the Layer-1 classifier.

* ``generate_synthetic`` builds CIC-IDS2017-style flows from parametric profiles. It
  exists so the whole system runs offline; it is NOT a benchmark, and numbers measured
  on it say nothing about real-network accuracy.
* ``load_cic_ids2017`` reads the real CIC-IDS2017 / CSE-CIC-IDS2018 "MachineLearningCSV"
  files into the same schema.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

from ml.schema import CIC2018_COLUMN_MAP, CIC_LABEL_MAP, FEATURES, KNOWN_CLASSES, NORMAL, ZERO_DAY_CLASSES, FlowRecord

META_COLUMNS = ["flow_id", "timestamp", "src_ip", "dst_ip", "protocol"]

# RFC 5737 documentation ranges stand in for "the internet" in synthetic data, so no
# real address is ever labelled an attacker.
_ATTACKER_POOLS: dict[str, list[str]] = {
    "DOS_HULK": ["198.51.100.11", "198.51.100.12"],
    "DDOS": [f"198.51.100.{i}" for i in range(40, 60)],
    "DOS_SLOWLORIS": ["198.51.100.21", "198.51.100.22"],
    "PORTSCAN": ["198.51.100.23", "203.0.113.24"],
    "SSH_PATATOR": ["203.0.113.31", "203.0.113.32"],
    "DOS_SLOWHTTPTEST": ["203.0.113.41"],
    "FTP_PATATOR": ["203.0.113.51"],
    "DOS_GOLDENEYE": ["203.0.113.61", "203.0.113.62"],
    "WEB_BRUTEFORCE": ["203.0.113.71"],
}
_C2_SERVERS = ["203.0.113.66", "203.0.113.67"]
_INFECTED_HOSTS = ["10.1.7.21", "10.1.7.45", "10.1.9.8"]
_SERVERS = ["10.0.0.10", "10.0.0.11", "10.0.0.20"]

# Every per-class number below is (median, log-sigma) of a log-normal draw.
_P = {
    # BENIGN sub-profiles (mixture)
    "web": dict(port=[80, 443], dur=(0.6, 1.1), fwd=(9, 0.6), bwd=(11, 0.6), flen=(190, 0.6), blen=(900, 0.7), cv=1.2),
    "dns": dict(port=[53], dur=(0.03, 0.6), fwd=(1.3, 0.3), bwd=(1.3, 0.3), flen=(55, 0.2), blen=(120, 0.4), cv=0.5, proto="udp"),
    "ssh": dict(port=[22], dur=(45, 1.0), fwd=(70, 0.8), bwd=(80, 0.8), flen=(60, 0.4), blen=(95, 0.5), cv=1.6),
    "mail": dict(port=[25, 21, 587], dur=(3.0, 0.8), fwd=(14, 0.5), bwd=(16, 0.5), flen=(110, 0.6), blen=(160, 0.6), cv=1.1),
    "stream": dict(port=[443], dur=(80, 0.6), fwd=(280, 0.7), bwd=(700, 0.7), flen=(95, 0.4), blen=(1250, 0.2), cv=0.9),
    # Attacks seen in training
    "DOS_HULK": dict(port=[80], dur=(0.09, 0.8), fwd=(6, 0.35), bwd=(5, 0.4), flen=(340, 0.25), blen=(1900, 0.3), cv=0.6),
    "DDOS": dict(port=[80], dur=(1.6, 0.9), fwd=(4, 0.3), bwd=(3, 0.4), flen=(8, 0.4), blen=(1900, 0.25), cv=0.5),
    "DOS_SLOWLORIS": dict(port=[80], dur=(95, 0.25), fwd=(9, 0.4), bwd=(4, 0.5), flen=(12, 0.5), blen=(3, 0.8), cv=0.35),
    "PORTSCAN": dict(port="scan", dur=(0.00008, 0.9), fwd=(1.2, 0.2), bwd=(0.8, 0.4), flen=(1.0, 0.8), blen=(1.5, 0.9), cv=0.3),
    "SSH_PATATOR": dict(port=[22], dur=(2.4, 0.35), fwd=(16, 0.22), bwd=(18, 0.22), flen=(95, 0.2), blen=(130, 0.2), cv=0.5),
    "BOTNET": dict(port=[8080, 6667, 4444, 1337, 9001], dur=(12, 0.7), fwd=(6, 0.3), bwd=(5, 0.3), flen=(70, 0.12), blen=(90, 0.12), cv=0.06),
    # Zero-day attacks (never in the default training set)
    "DOS_SLOWHTTPTEST": dict(port=[80], dur=(70, 0.35), fwd=(14, 0.4), bwd=(6, 0.5), flen=(38, 0.5), blen=(20, 0.7), cv=0.3),
    "FTP_PATATOR": dict(port=[21], dur=(4.0, 0.35), fwd=(11, 0.2), bwd=(13, 0.2), flen=(20, 0.25), blen=(35, 0.25), cv=0.45),
    "DOS_GOLDENEYE": dict(port=[80], dur=(9.0, 0.6), fwd=(9, 0.35), bwd=(6, 0.4), flen=(250, 0.3), blen=(1200, 0.4), cv=0.8),
    "WEB_BRUTEFORCE": dict(port=[80], dur=(5.0, 0.5), fwd=(12, 0.3), bwd=(10, 0.3), flen=(450, 0.3), blen=(300, 0.4), cv=0.7),
}
_BENIGN_MIX = {"web": 0.55, "dns": 0.2, "ssh": 0.06, "mail": 0.09, "stream": 0.10}


def _ln(rng: np.random.Generator, median: float, sigma: float, n: int) -> np.ndarray:
    return median * np.exp(sigma * rng.standard_normal(n))


def _gen_profile(profile: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    p = _P[profile]
    if p["port"] == "scan":
        low = rng.integers(1, 1025, n)
        high = rng.integers(1025, 65536, n)
        port = np.where(rng.random(n) < 0.6, low, high)
    else:
        port = rng.choice(p["port"], n)
    dur_s = np.clip(_ln(rng, *p["dur"], n), 2e-5, 119.0)
    fwd = np.maximum(1, np.rint(_ln(rng, *p["fwd"], n)))
    bwd = np.maximum(0, np.rint(_ln(rng, *p["bwd"], n)))
    flen = np.clip(_ln(rng, *p["flen"], n), 0, 1460)
    blen = np.where(bwd > 0, np.clip(_ln(rng, *p["blen"], n), 0, 1460), 0.0)
    scan = profile == "PORTSCAN"
    if scan:
        flen = np.where(rng.random(n) < 0.85, 0.0, flen)
        blen = np.where(rng.random(n) < 0.9, 0.0, blen)

    pkts = fwd + bwd
    fbytes, bbytes = fwd * flen, bwd * blen
    dur_us = dur_s * 1e6
    iat_mean = dur_us / np.maximum(pkts - 1, 1)
    cv = np.clip(_ln(rng, p["cv"], 0.25, n), 0.01, 4.0)
    iat_std = iat_mean * cv * (pkts > 2)
    idle = np.where(iat_mean * (1 + cv) > 5e6, iat_mean * (1 + cv), 0.0)
    active = np.where(idle > 0, np.maximum(dur_us - idle * np.maximum(pkts - 2, 1) * 0.5, 0) / np.maximum(pkts, 1), 0.0)

    tcp = p.get("proto", "tcp") == "tcp"
    one = np.ones(n)
    if scan:
        syn, ack, fin = one, (bwd > 0) * 1.0, np.zeros(n)
        rst = ((bwd > 0) & (rng.random(n) < 0.9)) * 1.0
        psh = np.zeros(n)
    elif tcp:
        syn = (rng.random(n) < 0.25) * 1.0 if profile in ("web", "ssh", "mail", "stream") else (rng.random(n) < 0.6) * 1.0
        ack = one
        fin_p = {"DOS_SLOWLORIS": 0.05, "DOS_SLOWHTTPTEST": 0.08, "DDOS": 0.2, "DOS_HULK": 0.3}.get(profile, 0.85)
        fin = (rng.random(n) < fin_p) * 1.0
        rst = (rng.random(n) < {"DOS_HULK": 0.35, "DDOS": 0.3, "DOS_GOLDENEYE": 0.3}.get(profile, 0.03)) * 1.0
        psh = (rng.random(n) < (0.9 if flen.mean() > 5 else 0.3)) * 1.0
    else:
        syn = ack = fin = rst = psh = np.zeros(n)

    win_f = rng.choice([8192, 29200, 65535, 64240], n) if tcp else np.zeros(n)
    if scan:
        win_f = rng.choice([1024, 2048, 4096], n)
    if profile in ("DOS_HULK", "DDOS", "DOS_GOLDENEYE"):
        win_f = rng.choice([256, 8192, 29200], n, p=[0.6, 0.2, 0.2])
    win_b = np.where(bwd > 0, rng.choice([229, 235, 28960, 65535], n), -1) if tcp else np.full(n, -1)

    all_bytes = fbytes + bbytes
    pl_mean = all_bytes / np.maximum(pkts, 1)
    pl_std = np.abs(flen - blen) / 2 * (bwd > 0) + _ln(rng, 5, 0.6, n) * (pkts > 2)
    df = pd.DataFrame({
        "Destination Port": port.astype(float),
        "Flow Duration": dur_us,
        "Total Fwd Packets": fwd,
        "Total Backward Packets": bwd,
        "Total Length of Fwd Packets": fbytes,
        "Total Length of Bwd Packets": bbytes,
        "Fwd Packet Length Mean": flen,
        "Bwd Packet Length Mean": blen,
        "Flow Bytes/s": all_bytes / dur_s,
        "Flow Packets/s": pkts / dur_s,
        "Flow IAT Mean": iat_mean,
        "Flow IAT Std": iat_std,
        "Fwd IAT Mean": dur_us / np.maximum(fwd - 1, 1) * (fwd > 1),
        "Bwd IAT Mean": dur_us / np.maximum(bwd - 1, 1) * (bwd > 1),
        "SYN Flag Count": syn,
        "ACK Flag Count": ack,
        "FIN Flag Count": fin,
        "RST Flag Count": rst,
        "PSH Flag Count": psh,
        "Init_Win_bytes_forward": win_f.astype(float),
        "Init_Win_bytes_backward": win_b.astype(float),
        "Active Mean": active,
        "Idle Mean": idle,
        "Packet Length Mean": pl_mean,
        "Packet Length Std": pl_std,
        "Down/Up Ratio": np.floor(bwd / np.maximum(fwd, 1)),
        "Average Packet Size": pl_mean * (1 + 1 / np.maximum(pkts, 1)),
        "act_data_pkt_fwd": np.rint(fwd * (flen > 0) * 0.8),
    })
    df["protocol"] = "tcp" if tcp else "udp"
    return df[FEATURES + ["protocol"]]


def _gen_class(label: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0:
        return pd.DataFrame(columns=FEATURES + ["protocol", "label", "src_ip", "dst_ip"])
    if label == NORMAL:
        names = list(_BENIGN_MIX)
        counts = rng.multinomial(n, list(_BENIGN_MIX.values()))
        df = pd.concat([_gen_profile(nm, int(c), rng) for nm, c in zip(names, counts) if c > 0])
        df["src_ip"] = [f"10.1.{rng.integers(1, 6)}.{rng.integers(2, 250)}" for _ in range(len(df))]
        external = rng.random(len(df)) < 0.7
        df["dst_ip"] = np.where(
            external,
            [f"192.0.2.{rng.integers(1, 250)}" for _ in range(len(df))],
            rng.choice(_SERVERS, len(df)),
        )
    elif label == "BOTNET":
        df = _gen_profile(label, n, rng)
        df["src_ip"] = rng.choice(_INFECTED_HOSTS, n)
        df["dst_ip"] = rng.choice(_C2_SERVERS, n)
    else:
        df = _gen_profile(label, n, rng)
        df["src_ip"] = rng.choice(_ATTACKER_POOLS[label], n)
        df["dst_ip"] = rng.choice(_SERVERS[:2], n)
    df["label"] = label
    return df


def generate_synthetic(
    counts: dict[str, int] | None = None,
    n: int = 20_000,
    classes: Sequence[str] | None = None,
    benign_fraction: float = 0.5,
    seed: int = 7,
    start_time: float = 0.0,
    duration_s: float = 3600.0,
) -> pd.DataFrame:
    """Return a shuffled, time-ordered DataFrame: FEATURES + meta columns + ``label``.

    Pass ``counts`` for exact per-class sizes, or ``n`` + ``classes`` for a mix in which
    NORMAL takes ``benign_fraction`` and the attack classes share the rest equally.
    """
    rng = np.random.default_rng(seed)
    if counts is None:
        classes = list(classes or KNOWN_CLASSES)
        attacks = [c for c in classes if c != NORMAL]
        counts = {}
        if NORMAL in classes:
            counts[NORMAL] = int(n * benign_fraction) if attacks else n
        rest = n - counts.get(NORMAL, 0)
        for c in attacks:
            counts[c] = rest // len(attacks)
    unknown = set(counts) - {NORMAL} - (set(_P) - set(_BENIGN_MIX))
    if unknown:
        raise ValueError(f"No synthetic profile for class(es): {sorted(unknown)}")

    df = pd.concat([_gen_class(c, k, rng) for c, k in counts.items()], ignore_index=True)
    # Attacks arrive in bursts; benign traffic is spread over the whole window.
    ts = np.empty(len(df))
    for label, idx in df.groupby("label").indices.items():
        if label == NORMAL:
            ts[idx] = rng.uniform(0, duration_s, len(idx))
        else:
            centre = rng.uniform(0.1, 0.9) * duration_s
            ts[idx] = np.clip(centre + rng.normal(0, duration_s * 0.01, len(idx)), 0, duration_s)
    df["timestamp"] = start_time + ts
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["flow_id"] = [f"f{seed}-{i:07d}" for i in range(len(df))]
    df[FEATURES] = df[FEATURES].astype(float)
    return df[["flow_id", "timestamp", "src_ip", "dst_ip", "protocol", *FEATURES, "label"]]


def load_cic_ids2017(paths: Iterable[str | Path], max_rows_per_file: int | None = None) -> pd.DataFrame:
    """Load CIC-IDS2017 / CSE-CIC-IDS2018 MachineLearningCSV files into our schema.

    Those CSVs carry no IP addresses, so ``src_ip``/``dst_ip`` are filled with
    placeholders and the Responder's blocking step cannot be exercised on them; the
    ``GeneratedLabelledFlows`` variant (which has ``Source IP``) is used when present.
    """
    frames = []
    for path in paths:
        raw = pd.read_csv(path, nrows=max_rows_per_file, encoding="latin-1", low_memory=False)
        raw.columns = [c.strip() for c in raw.columns]
        raw = raw.rename(columns=CIC2018_COLUMN_MAP)  # no-op for CIC-IDS2017 headers
        missing = [c for c in FEATURES if c not in raw.columns]
        if missing:
            raise ValueError(f"{path}: missing expected columns {missing}")
        if "Label" not in raw.columns:
            raise ValueError(f"{path}: no 'Label' column")
        df = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan)
        labels = raw["Label"].astype(str).str.strip()
        df = df[labels != "Label"].copy()  # the 2018 files repeat the header row mid-file
        labels = labels[labels != "Label"]
        df["label"] = labels.map(CIC_LABEL_MAP).fillna(
            labels.str.upper().str.replace(r"[^A-Z0-9]+", "_", regex=True)
        )
        df["src_ip"] = raw.loc[df.index, "Source IP"].astype(str) if "Source IP" in raw.columns else "0.0.0.0"
        df["dst_ip"] = raw.loc[df.index, "Destination IP"].astype(str) if "Destination IP" in raw.columns else "0.0.0.0"
        df["protocol"] = "tcp"
        frames.append(df.dropna(subset=FEATURES))
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = np.arange(len(out), dtype=float)
    out["flow_id"] = [f"cic-{i:08d}" for i in range(len(out))]
    return out[["flow_id", "timestamp", "src_ip", "dst_ip", "protocol", *FEATURES, "label"]]


def iter_flows(df: pd.DataFrame) -> Iterator[FlowRecord]:
    """Turn dataset rows into FlowRecords (ground truth kept only for evaluation)."""
    has_label = "label" in df.columns
    for row in df.to_dict(orient="records"):
        yield FlowRecord(
            flow_id=str(row["flow_id"]),
            timestamp=float(row["timestamp"]),
            src_ip=str(row["src_ip"]),
            dst_ip=str(row["dst_ip"]),
            dst_port=int(row["Destination Port"]),
            protocol=str(row.get("protocol", "tcp")),
            features={f: float(row[f]) for f in FEATURES},
            true_label=str(row["label"]) if has_label else None,
        )


def mixed_stream(n: int = 600, seed: int = 11, zero_day_fraction: float = 0.25, benign_fraction: float = 0.5) -> pd.DataFrame:
    """A demo traffic stream: benign + known attacks + zero-day attacks."""
    n_benign = int(n * benign_fraction)
    n_zero = int(n * zero_day_fraction)
    n_known = n - n_benign - n_zero
    known = [c for c in KNOWN_CLASSES if c != NORMAL]
    counts = {NORMAL: n_benign}
    counts.update({c: n_known // len(known) for c in known})
    counts.update({c: n_zero // len(ZERO_DAY_CLASSES) for c in ZERO_DAY_CLASSES})
    return generate_synthetic(counts=counts, seed=seed, duration_s=1800.0)
