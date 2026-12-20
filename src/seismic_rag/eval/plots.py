"""Generate reproducible PNG charts from ablation outputs for README presentation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from seismic_rag.config import RESULTS_DIR

_SHORT_LABELS = {
    "1_fixed_dense_hdr": "1. Fixed + Dense",
    "2_section_dense_hdr": "2. Section + Dense",
    "3_section_bm25_hdr": "3. Section + BM25",
    "4_section_hybrid_rrf_hdr": "4. Section + Hybrid RRF",
    "5_section_dense_rerank_hdr": "5. Section + Dense + Rerank",
    "6_section_hybrid_rerank_hdr": "6. Section + Hybrid + Rerank ★",
    "7_section_hybrid_rerank_nohdr": "7. Section + Hybrid + Rerank (No Hdr)",
    "8_fixed_hybrid_rerank_hdr": "8. Fixed + Hybrid + Rerank",
}


def plot_ablation_comparison(
    summary_path: Path = RESULTS_DIR / "ablation_summary.json",
    out_path: Path = RESULTS_DIR / "ablation_comparison.png",
) -> Path:
    """Plot 8-run ablation metrics and stratified baseline-vs-best nDCG@10 comparison."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = summary["runs"]

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left panel: nDCG@10, MRR, Recall@5 across all 8 configs
    names = [_SHORT_LABELS.get(r["settings"]["name"], r["settings"]["name"]) for r in runs][::-1]
    ndcg = [r["retrieval"]["ndcg_at_10"] for r in runs][::-1]
    mrr = [r["retrieval"]["mrr"] for r in runs][::-1]
    r5 = [r["retrieval"]["recall_at_5"] for r in runs][::-1]

    y = np.arange(len(names))
    h = 0.25
    ax1.barh(y + h, r5, height=h, label="Recall@5", color="#0284c7", alpha=0.9)
    ax1.barh(y, mrr, height=h, label="MRR", color="#0d9488", alpha=0.9)
    bars_ndcg = ax1.barh(y - h, ndcg, height=h, label="nDCG@10", color="#f59e0b", alpha=0.95)

    for b, val in zip(bars_ndcg, ndcg):
        ax1.text(val + 0.012, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.set_xlim(0, 1.16)
    ax1.set_ylim(-0.6, len(names) - 0.35)
    ax1.set_xlabel("Score (Golden Answerable N=40)")
    ax1.set_title("Retrieval Ablation Across 8 Configurations", fontsize=11.5, fontweight="bold", pad=24)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=True, fontsize=9)

    # Right panel: Stratified nDCG@10 (Baseline Run 1 vs Best Run 6)
    run1 = next(r for r in runs if r["settings"]["name"] == "1_fixed_dense_hdr")
    run6 = next(r for r in runs if r["settings"]["name"] == "6_section_hybrid_rerank_hdr")
    slices = [
        ("factoid", "Factoid\n(N=25)"),
        ("comparative", "Comparative\n(N=15)"),
        ("table_or_eq", "Table / Eq\n(N=16)"),
        ("prose_only", "Prose Only\n(N=24)"),
    ]
    x = np.arange(len(slices))
    w = 0.34
    base_vals = [run1["stratified"][k]["ndcg_at_10"] for k, _ in slices]
    best_vals = [run6["stratified"][k]["ndcg_at_10"] for k, _ in slices]

    b1 = ax2.bar(x - w / 2, base_vals, width=w, label="1. Fixed + Dense (Baseline)", color="#94a3b8")
    b2 = ax2.bar(x + w / 2, best_vals, width=w, label="6. Section + Hybrid + Rerank", color="#059669")

    for rect, bv, gv in zip(b2, base_vals, best_vals):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            gv + 0.02,
            f"{gv:.3f}\n(+{gv - bv:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#065f46",
        )
    for rect, bv in zip(b1, base_vals):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            bv + 0.015,
            f"{bv:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in slices], fontsize=9.5)
    ax2.set_ylim(0, 1.24)
    ax2.set_ylabel("nDCG@10")
    ax2.set_title("Stratified nDCG@10: Baseline vs. Best", fontsize=11.5, fontweight="bold", pad=24)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_abstention_distribution(
    summary_path: Path = RESULTS_DIR / "ablation_summary.json",
    results_dir: Path = RESULTS_DIR,
    out_path: Path = RESULTS_DIR / "abstention_distribution.png",
) -> Path:
    """Plot reranker-logit separation for Run 6 and ROC curves across calibrated runs."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs_by_name = {r["settings"]["name"]: r for r in summary["runs"]}
    thr = runs_by_name["6_section_hybrid_rerank_hdr"]["abstention"]["threshold"]

    rows6 = [
        json.loads(line)
        for line in (results_dir / "6_section_hybrid_rerank_hdr.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    factoid_scores = [r["top_calibrated_score"] for r in rows6 if r["category"] == "factoid"]
    comp_scores = [r["top_calibrated_score"] for r in rows6 if r["category"] == "comparative"]
    decoy_rows = [r for r in rows6 if r["category"] == "decoy"]
    decoy_scores = [r["top_calibrated_score"] for r in decoy_rows]

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    rng = np.random.default_rng(42)
    # Strip plot of reranker logits
    groups = [
        ("Decoys\n(N=10)", decoy_scores, 0, "#dc2626"),
        ("Comparative\n(N=15)", comp_scores, 1, "#0284c7"),
        ("Factoid\n(N=25)", factoid_scores, 2, "#059669"),
    ]
    for _, scores, y_pos, color in groups:
        jitter = rng.uniform(-0.18, 0.18, size=len(scores))
        ax1.scatter(scores, np.full(len(scores), y_pos) + jitter, color=color, alpha=0.85, s=48, edgecolors="white", linewidth=0.6)
        med = float(np.median(scores))
        ax1.plot([med, med], [y_pos - 0.25, y_pos + 0.25], color="#1e293b", linewidth=2)

    ax1.axvline(thr, color="#d97706", linestyle="--", linewidth=2, label=f"Dev-Calibrated Threshold ({thr:.2f})")
    ax1.axvspan(-5.2, thr, color="#fef3c7", alpha=0.35, zorder=0)

    # Annotate the two false-pass decoys above threshold
    for r in decoy_rows:
        if r["top_calibrated_score"] >= thr:
            is_g48 = r["question_id"] == "g_48"
            ax1.annotate(
                f"{r['question_id']} ({r['top_calibrated_score']:.2f})",
                xy=(r["top_calibrated_score"], 0),
                xytext=(r["top_calibrated_score"] + (0.6 if is_g48 else 0.35), 0.36 if is_g48 else -0.44),
                fontsize=8.5,
                color="#991b1b",
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
            )

    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels([g[0] for g in groups], fontsize=9.5)
    ax1.set_xlim(-5.2, 10.0)
    ax1.set_ylim(-0.72, 2.55)
    ax1.set_xlabel("Top-1 Reranker Logit (BAAI/bge-reranker-base)")
    ax1.set_title("Abstention Score Separation (Run 6: 0/40 False Abst., 8/10 Decoy Abst.)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    # Right panel: ROC curves for key calibrated configs
    roc_configs = [
        ("8_fixed_hybrid_rerank_hdr", "8. Fixed + Hybrid + Rerank", "#7c3aed", "-"),
        ("6_section_hybrid_rerank_hdr", "6. Section + Hybrid + Rerank", "#059669", "-"),
        ("2_section_dense_hdr", "2. Section + Dense (No Rerank)", "#0284c7", "--"),
        ("7_section_hybrid_rerank_nohdr", "7. Section + Hybrid + Rerank (No Hdr)", "#ea580c", "-."),
    ]
    for run_name, label, color, ls in roc_configs:
        rows = [
            json.loads(line)
            for line in (results_dir / f"{run_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        y_true = [1 if r["is_answerable"] else 0 for r in rows]
        y_score = [r["top_calibrated_score"] for r in rows]
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auroc = runs_by_name[run_name]["abstention"]["auroc"]
        ax2.plot(fpr, tpr, linestyle=ls, linewidth=2.0, color=color, label=f"{label} (AUROC={auroc:.3f})")

    ax2.plot([0, 1], [0, 1], linestyle=":", color="#94a3b8", linewidth=1.2)
    ax2.set_xlabel("False Pass Rate on Decoys (1 - Decoy Abstention)")
    ax2.set_ylabel("True Pass Rate on Answerable Queries")
    ax2.set_title("Abstention ROC Curves (Calibrated Runs)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.2)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots() -> tuple[Path, Path]:
    """Generate both README figures from the latest ablation outputs."""
    p1 = plot_ablation_comparison()
    p2 = plot_abstention_distribution()
    return p1, p2
