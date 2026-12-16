"""Evaluate the full pipeline and draw the five result graphs.

    python -m evaluation.evaluate                 # synthetic data, offline
    python -m evaluation.evaluate --n 6000 --out evaluation/results

Everything is measured in a throwaway workspace with the offline reasoner (no API
calls). On the bundled synthetic generator the numbers show how the system behaves;
they are not benchmark results.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from agents.graph import AegisPipeline
from agents.llm import InvestigationCase
from agents.services import Services, build_services
from agents.tools.flow_features import get_flow_features
from agents.tools.rag_store import KB_LABELS
from config.settings import Settings
from ml.data import iter_flows, load_cic_ids2017, mixed_stream
from ml.schema import NORMAL, ZERO_DAY_CLASSES, family_of
from ml.train import resolve_backend, train_initial

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # fixed categorical order
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def _bars(ax: Any, labels: list[str], series: dict[str, list[float]], colors: list[str], fmt: str = "{:.2f}") -> None:
    width = 0.8 / len(series)
    x = np.arange(len(labels))
    for i, ((name, vals), color) in enumerate(zip(series.items(), colors)):
        pos = x + (i - (len(series) - 1) / 2) * width
        rects = ax.bar(pos, vals, width * 0.92, label=name, color=color)
        for r, v in zip(rects, vals):
            ax.annotate(fmt.format(v), (r.get_x() + r.get_width() / 2, r.get_height()), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=min(len(series), 2))


def run(sv: Services, stream: pd.DataFrame) -> pd.DataFrame:
    """Process the stream; one row per flow with ground truth and every decision."""
    pipeline = AegisPipeline(sv)
    s = sv.settings
    rows = []
    for flow in iter_flows(stream):
        st = pipeline.process(flow)
        first_route = st.audit_trail[0]["decision"].split(" -> ")[-1]
        row: dict[str, Any] = {
            "flow_id": flow.flow_id, "true_class": flow.true_label, "true_family": family_of(flow.true_label or ""),
            "l1_prediction": st.l1_prediction, "l1_closed": st.l1_closed_set_label, "l1_confidence": st.l1_confidence,
            "first_route": first_route, "final_route": st.route, "suggested_label": st.suggested_label,
            "label_confidence": st.label_confidence, "status": st.execution_status, "severity": st.threat_severity,
            **{f"ms_{k}": v for k, v in st.timings_ms.items()},
        }
        # Baseline: a closed-set classifier forces every flow into a known class.
        row["baseline_family"] = family_of(st.l1_closed_set_label or NORMAL)
        row["ours_family"] = "HUMAN_REVIEW" if st.route == "human_review" else family_of(st.final_label)
        if first_route == "investigate":
            # Re-ask the reasoner with no threshold, to sweep the auto-label gate offline.
            summ = get_flow_features(st.raw_flow_metrics, st.flow_meta, st.flow_context, allow_test_nets=s.firewall_allow_test_nets)
            cands = sv.kb.query(summ.text, k=s.rag_top_k)
            d = sv.reasoner.decide(InvestigationCase(
                flow_id=st.flow_id, summary=summ.text, tags=summ.tags, key_metrics=summ.key_metrics,
                l1_prediction=st.l1_prediction, l1_confidence=st.l1_confidence, l1_closed_set_label=st.l1_closed_set_label,
                candidates=cands, allowed_labels=KB_LABELS, auto_label_threshold=0.0))
            row["proposed_label"], row["proposed_confidence"] = d.label, d.confidence
        rows.append(row)
    return pd.DataFrame(rows)


def analyse(df: pd.DataFrame, out: Path, threshold: float, title_note: str) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {"flows": int(len(df))}
    families = [f for f in sorted(df.true_family.unique())]

    # ---- binary detection (attack vs benign) --------------------------------
    truth = (df.true_family != NORMAL).to_numpy()
    for name, col in (("baseline_closed_set", "baseline_family"), ("aegis", "ours_family")):
        flagged = (df[col] != NORMAL).to_numpy()  # HUMAN_REVIEW counts as flagged
        p, r, f, _ = precision_recall_fscore_support(truth, flagged, average="binary", zero_division=0)
        fpr = float((flagged & ~truth).sum() / max((~truth).sum(), 1))
        metrics[f"detection_{name}"] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                        "f1": round(float(f), 4), "false_positive_rate": round(fpr, 4)}

    # ---- graph 1: F1 per attack family, ours vs closed-set baseline ----------
    f1_base = f1_score(df.true_family, df.baseline_family, labels=families, average=None, zero_division=0)
    f1_ours = f1_score(df.true_family, df.ours_family, labels=families, average=None, zero_division=0)
    metrics["family_f1"] = {f: {"baseline": round(float(b), 4), "aegis": round(float(o), 4)} for f, b, o in zip(families, f1_base, f1_ours)}
    metrics["family_macro_f1"] = {"baseline": round(float(f1_base.mean()), 4), "aegis": round(float(f1_ours.mean()), 4)}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _bars(ax, families, {"Closed-set Layer 1 only": list(f1_base), "Aegis-IDS (auto decisions)": list(f1_ours)}, [BLUE, ORANGE])
    _style(ax, f"Graph 1: F1-score by attack family{title_note}", "Attack family", "F1-score")
    ax.set_ylim(0, 1.12)
    fig.tight_layout(); fig.savefig(out / "graph1_f1_by_family.png", dpi=160); plt.close(fig)

    # ---- graph 2: auto-label rate and precision vs threshold -----------------
    inv = df[df.first_route == "investigate"].dropna(subset=["proposed_confidence"])
    ts = np.round(np.arange(0.30, 0.96, 0.05), 2)
    rate, prec = [], []
    for t in ts:
        sel = inv[inv.proposed_confidence >= t]
        rate.append(100 * len(sel) / max(len(inv), 1))
        prec.append(100 * float((sel.proposed_label == sel.true_family).mean()) if len(sel) else float("nan"))
    metrics["threshold_sweep"] = [{"threshold": float(t), "auto_label_rate_pct": round(r, 2), "precision_pct": None if np.isnan(p) else round(p, 2)} for t, r, p in zip(ts, rate, prec)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ts, rate, color=BLUE, linewidth=2, marker="o", markersize=5, label="Auto-label rate")
    ax.plot(ts, prec, color=ORANGE, linewidth=2, marker="s", markersize=5, label="Auto-label precision")
    ax.axvline(threshold, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"current gate {threshold:.2f}", (threshold, 4), xytext=(4, 0), textcoords="offset points", fontsize=8, color=MUTED)
    _style(ax, f"Graph 2: auto-labelling vs confidence threshold{title_note}", "Confidence threshold for auto_label", "Percent of investigated flows")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "graph2_threshold_sweep.png", dpi=160); plt.close(fig)

    # ---- graph 3: human-review workload --------------------------------------
    n = np.arange(1, len(df) + 1)
    paper2 = np.cumsum((df.first_route == "investigate").to_numpy())  # every unknown goes to an expert
    ours = np.cumsum((df.final_route == "human_review").to_numpy())
    metrics["human_review"] = {"expert_labels_everything": int(paper2[-1]), "aegis": int(ours[-1]),
                               "reduction_pct": round(100 * (1 - ours[-1] / max(paper2[-1], 1)), 2)}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(n, paper2, color=BLUE, linewidth=2, label="Every unknown flow to an expert (Paper 2 workflow)")
    ax.plot(n, ours, color=ORANGE, linewidth=2, label="Aegis-IDS: only genuinely unsure flows")
    ax.annotate(str(int(paper2[-1])), (n[-1], paper2[-1]), xytext=(4, 0), textcoords="offset points", fontsize=9, color=MUTED)
    ax.annotate(str(int(ours[-1])), (n[-1], ours[-1]), xytext=(4, 0), textcoords="offset points", fontsize=9, color=MUTED)
    _style(ax, f"Graph 3: cumulative flows needing a human{title_note}", "Flows processed", "Cumulative flows sent to human review")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "graph3_human_review.png", dpi=160); plt.close(fig)

    # ---- graph 4: zero-day detection per held-out class ----------------------
    zero = [c for c in ZERO_DAY_CLASSES if c in set(df.true_class)]
    if zero:
        base_flag, ours_flag, ours_family = [], [], []
        for c in zero:
            g = df[df.true_class == c]
            base_flag.append(100 * float((g.baseline_family != NORMAL).mean()))
            ours_flag.append(100 * float((g.ours_family != NORMAL).mean()))
            ours_family.append(100 * float((g.ours_family == g.true_family).mean()))
        metrics["zero_day"] = {c: {"baseline_flagged_pct": round(b, 2), "aegis_flagged_pct": round(o, 2), "aegis_correct_family_pct": round(f, 2)}
                               for c, b, o, f in zip(zero, base_flag, ours_flag, ours_family)}
        fig, ax = plt.subplots(figsize=(9, 4.8))
        _bars(ax, zero, {"Closed-set Layer 1: flagged as an attack": base_flag,
                         "Aegis-IDS: flagged (labelled or escalated)": ours_flag,
                         "Aegis-IDS: correct family, automatically": ours_family}, [BLUE, ORANGE, AQUA], fmt="{:.0f}")
        _style(ax, f"Graph 4: zero-day detection rate{title_note}", "Attack family held out of training", "Percent of flows")
        ax.set_ylim(0, 112)
        fig.tight_layout(); fig.savefig(out / "graph4_zero_day.png", dpi=160); plt.close(fig)

    # ---- graph 5: latency per stage ------------------------------------------
    stages = [c for c in ("ms_triage", "ms_investigator", "ms_responder") if c in df.columns]
    lat = {c[3:]: {"mean_ms": round(float(df[c].mean()), 3), "p95_ms": round(float(df[c].quantile(0.95)), 3), "flows": int(df[c].notna().sum())} for c in stages}
    metrics["latency"] = lat
    fig, ax = plt.subplots(figsize=(7, 4.4))
    _bars(ax, [k.capitalize() for k in lat], {"Mean": [v["mean_ms"] for v in lat.values()], "95th percentile": [v["p95_ms"] for v in lat.values()]}, [BLUE, ORANGE])
    _style(ax, f"Graph 5: latency per pipeline stage{title_note}", "Pipeline stage", "Milliseconds per flow")
    fig.tight_layout(); fig.savefig(out / "graph5_latency.png", dpi=160); plt.close(fig)

    df.to_csv(out / "per_flow_results.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4000, help="flows in the test stream")
    ap.add_argument("--train-n", type=int, default=20_000)
    ap.add_argument("--backend", choices=["gru", "xgb"], default="xgb")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out", default="evaluation/results")
    ap.add_argument("--cic", nargs="*", help="CIC-IDS2017 CSVs: train on known classes, test on all")
    ap.add_argument("--holdout", nargs="*", default=ZERO_DAY_CLASSES, help="classes kept out of training (with --cic)")
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix="aegis-eval-")
    settings = Settings(_env_file=None, data_dir=work, models_dir=f"{work}/models", db_path=f"{work}/aegis.db",
                        chroma_persist_dir=f"{work}/chroma", reports_dir=f"{work}/reports",
                        firewall_allow_test_nets=True, firewall_dry_run=True, llm_provider="offline")
    sv = build_services(settings)
    backend = resolve_backend(args.backend)
    if args.cic:
        data = load_cic_ids2017(args.cic).sample(frac=1.0, random_state=args.seed)
        test = data.groupby("label", group_keys=False).head(max(args.n // data.label.nunique(), 50))
        train = data.drop(test.index)
        train = train[~train.label.isin(args.holdout)]
        train = train[train.groupby("label")["label"].transform("size") >= 50]
        res = train_initial(sv.registry, df=train, backend=backend, seed=args.seed)
        stream, note = test.sort_values("timestamp"), " (CIC-IDS2017)"
    else:
        res = train_initial(sv.registry, backend=backend, n=args.train_n, seed=7)
        stream, note = mixed_stream(n=args.n, seed=args.seed), " (synthetic data)"
    df = run(sv, stream)
    metrics = analyse(df, Path(args.out), settings.auto_label_min_confidence, note)
    metrics["setup"] = {"backend": backend, "reasoner": sv.reasoner.name, "embedder": sv.kb.embedder.name,
                        "model_holdout_metrics": res.metrics, "selected_features": res.selected_features,
                        "data": "CIC-IDS2017" if args.cic else "synthetic"}
    (Path(args.out) / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("threshold_sweep",)}, indent=2))
    print(f"\nGraphs and metrics written to {args.out}/")


if __name__ == "__main__":
    main()
