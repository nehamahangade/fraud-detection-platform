"""Model-evaluation figures, in the same visual system as the EDA figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from fraud_detection.analysis.plots import (
    BLUE,
    GRID,
    ORANGE,
    SURFACE,
    TEXT,
    TEXT_2,
    _subtitle,
    apply_style,
    pct,
)

AQUA, YELLOW = "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]


def fig_model_comparison(val: pd.DataFrame, selected: str) -> plt.Figure:
    apply_style()
    t = val.sort_values("val_pr_auc")
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(t) + 1.6))
    y = np.arange(len(t))
    colors = [ORANGE if lab == selected else BLUE for lab in t["label"]]
    ax.barh(y, t["val_pr_auc"], color=colors, height=0.62, edgecolor=SURFACE)
    ax.errorbar(
        t["val_pr_auc"],
        y,
        xerr=[t["val_pr_auc"] - t["val_pr_auc_ci_low"], t["val_pr_auc_ci_high"] - t["val_pr_auc"]],
        fmt="none",
        ecolor=TEXT,
        elinewidth=0.9,
        capsize=2,
    )
    for yi, v in zip(y, t["val_pr_auc"], strict=True):
        ax.text(t["val_pr_auc_ci_high"].max() + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT_2)
    ax.set_yticks(y, t["label"])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, t["val_pr_auc_ci_high"].max() + 0.08)
    ax.set_xlabel("validation PR-AUC (average precision); whiskers = 95% bootstrap CI")
    _subtitle(
        fig,
        "Candidate models on the validation window",
        f"Orange = selected ({selected}). Base rate ≈ {val['val_base_rate'].iloc[0]:.3f}.",
    )
    return fig


def fig_pr_curves(y: np.ndarray, scores: dict[str, np.ndarray], title: str, base_rate: float) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    for (label, s), color in zip(scores.items(), SERIES, strict=False):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=color, lw=2, label=label)
    ax.axhline(base_rate, color=TEXT_2, lw=1, ls="--")
    ax.text(0.01, base_rate, f"base rate {base_rate:.2%}", ha="left", va="bottom", fontsize=8, color=TEXT_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.legend(loc="upper right")
    _subtitle(fig, title, "Best configuration of each model family; holdout window (never used for choices).")
    return fig


def fig_threshold(sweep: pd.DataFrame, chosen: float, alert_cost: float) -> plt.Figure:
    apply_style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"hspace": 0.15})
    a1.plot(sweep["threshold"], sweep["precision"], color=BLUE, label="precision")
    a1.plot(sweep["threshold"], sweep["recall"], color=ORANGE, label="recall")
    a1.plot(sweep["threshold"], sweep["f1"], color=AQUA, label="F1")
    a1.yaxis.set_major_formatter(pct)
    a1.legend(loc="center right")
    a1.set_ylabel("rate")
    a2.plot(sweep["threshold"], sweep["cost_index_vs_flag_nothing"], color=BLUE)
    a2.set_ylabel("hypothetical cost index\n(1.0 = flag nothing)")
    a2.set_xlabel("decision threshold on calibrated probability")
    for ax in (a1, a2):
        ax.axvline(chosen, color=TEXT, lw=1.2, ls="--")
    a2.text(chosen, a2.get_ylim()[1], f" chosen {chosen:.3f}", va="top", fontsize=8, color=TEXT)
    _subtitle(
        fig,
        "Threshold analysis on the validation window",
        f"HYPOTHETICAL costs: ${alert_cost:g} per alert; a missed fraud costs its amount. Not savings.",
    )
    return fig


def fig_reliability(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    lim = max(float(t[["mean_predicted", "observed_rate"]].max().max()) for t in tables.values()) * 1.05
    ax.plot([0, lim], [0, lim], color=GRID, lw=1.5, zorder=0)
    for (name, t), color in zip(tables.items(), SERIES, strict=False):
        ax.plot(t["mean_predicted"], t["observed_rate"], marker="o", ms=4, color=color, label=name)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("mean predicted probability (equal-count bins)")
    ax.set_ylabel("observed fraud rate")
    ax.legend(loc="upper left")
    _subtitle(fig, "Calibration on the holdout window", "Diagonal = perfectly calibrated.")
    return fig


def fig_importance(imp: pd.DataFrame, family_imp: pd.DataFrame, top: int = 25) -> plt.Figure:
    apply_style()
    t = imp.head(top).iloc[::-1]
    f = family_imp.iloc[::-1]
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(13, 0.3 * top + 1.6), gridspec_kw={"wspace": 0.55, "width_ratios": [1.1, 1]}
    )
    a1.barh(np.arange(len(t)), t["share"], color=BLUE, height=0.62, edgecolor=SURFACE)
    a1.set_yticks(np.arange(len(t)), t["feature"])
    a1.xaxis.set_major_formatter(pct)
    a1.grid(axis="y", visible=False)
    a1.set_title(f"Top {top} features")
    a1.set_xlabel("share of total gain")
    a2.barh(np.arange(len(f)), f["share"], color=BLUE, height=0.62, edgecolor=SURFACE)
    a2.set_yticks(np.arange(len(f)), f["spec"])
    a2.xaxis.set_major_formatter(pct)
    a2.grid(axis="y", visible=False)
    a2.set_title("By feature family")
    a2.set_xlabel("share of total gain")
    _subtitle(
        fig,
        "XGBoost feature importance (gain)",
        "Gain measures how much splits on a feature improved the training objective; not causal.",
    )
    return fig
