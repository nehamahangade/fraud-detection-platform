"""SHAP figures in the project's visual system.

Colour roles: orange = pushes risk up, blue = pushes risk down (the class colours used
throughout the reports). Feature values use the single-hue blue ramp (light = low,
dark = high); missing values are drawn in neutral gray so missingness is never mistaken for
a low value.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_detection.analysis.plots import (
    BLUE,
    GRID,
    ORANGE,
    SEQ,
    SURFACE,
    TEXT,
    TEXT_2,
    _subtitle,
    apply_style,
)
from fraud_detection.evaluation.plots import pct

MISSING = "#b3b3b3"


def fig_global_importance(
    imp: pd.DataFrame, fam: pd.DataFrame, top: int = 20, labels: dict[str, str] | None = None
) -> plt.Figure:
    """``labels`` maps model inputs to display labels; the original names are used without it."""
    apply_style()
    labels = labels or {}
    t = imp.head(top).iloc[::-1]
    f = fam.iloc[::-1]
    fig, (a1, a2) = plt.subplots(
        1,
        2,
        figsize=(13, 0.3 * max(top, len(f)) + 1.8),
        gridspec_kw={"wspace": 0.6, "width_ratios": [1.1, 1]},
    )
    a1.barh(np.arange(len(t)), t["mean_abs_shap"], color=BLUE, height=0.62, edgecolor=SURFACE)
    a1.set_yticks(np.arange(len(t)), [labels.get(f, f) for f in t["feature"]])
    a1.set_title(f"Top {top} model inputs")
    a1.set_xlabel("mean |SHAP| (log-odds)")
    a2.barh(np.arange(len(f)), f["share"], color=BLUE, height=0.62, edgecolor=SURFACE)
    a2.set_yticks(np.arange(len(f)), f["family"])
    a2.xaxis.set_major_formatter(pct)
    a2.set_title("By feature family")
    a2.set_xlabel("share of mean |family SHAP|")
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
    _subtitle(
        fig,
        "What the model relies on (holdout sample)",
        "Average size of each input's push on individual scores. Attribution, not causation.",
    )
    return fig


def fig_beeswarm(
    values: pd.DataFrame,
    X: pd.DataFrame,
    features: list[str],
    seed: int = 42,
    max_points: int = 4000,
    coded: set[str] | None = None,
    labels: dict[str, str] | None = None,
) -> plt.Figure:
    """Each dot is one transaction: x = SHAP value, colour = the feature's value (gray = missing).

    ``labels`` maps model inputs to display labels for the axis; the data is always read by the
    original column name.
    """
    apply_style()
    labels = labels or {}
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(values), min(max_points, len(values)), replace=False)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(features) + 1.8))
    for k, f in enumerate(features[::-1]):
        s = values[f].to_numpy()[idx]
        v = X[f].to_numpy(dtype=float)[idx]
        miss = np.isnan(v)
        rank = pd.Series(v).rank(pct=True).to_numpy()
        y = k + rng.uniform(-0.3, 0.3, len(s))
        ax.scatter(s[miss], y[miss], s=4, color=MISSING, linewidths=0, alpha=0.7, rasterized=True)
        ax.scatter(
            s[~miss],
            y[~miss],
            s=4,
            c=rank[~miss],
            cmap=SEQ,
            vmin=0,
            vmax=1,
            linewidths=0,
            alpha=0.8,
            rasterized=True,
        )
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.set_yticks(np.arange(len(features)), [labels.get(f, f) for f in features[::-1]])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value (log-odds): right = raises risk, left = lowers risk")
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("feature value (percentile; gray dots = missing)", color=TEXT_2)
    cb.outline.set_visible(False)
    _subtitle(
        fig,
        "SHAP summary: direction and spread per input",
        f"{len(idx):,} sampled holdout transactions. Colour = value rank within the feature"
        + (
            f"; for coded categories ({', '.join(sorted(labels.get(f, f) for f in set(features) & coded))}) "
            "the colour is an arbitrary "
            "code, not an order."
            if coded and set(features) & coded
            else "."
        ),
    )
    return fig


def fig_dependence(
    values: pd.DataFrame,
    X: pd.DataFrame,
    features: list[str],
    labels: dict[str, str],
    seed: int = 42,
    max_points: int = 6000,
    log_x: set[str] | None = None,
) -> plt.Figure:
    """SHAP value against feature value; missing values shown in a separate strip on the left."""
    apply_style()
    log_x = log_x or set()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(values), min(max_points, len(values)), replace=False)
    n = len(features)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(13, 3.6 * rows), squeeze=False, gridspec_kw={"hspace": 0.55, "wspace": 0.28}
    )
    for ax, f in zip(axes.ravel(), features, strict=False):
        s = values[f].to_numpy()[idx]
        v = X[f].to_numpy(dtype=float)[idx]
        miss = np.isnan(v)
        pres = ~miss
        xv = np.log10(np.clip(v[pres], 1e-3, None)) if f in log_x else v[pres]
        colors = np.where(s[pres] > 0, ORANGE, BLUE)
        ax.scatter(xv, s[pres], s=5, c=colors, linewidths=0, alpha=0.5, rasterized=True)
        if miss.any():
            lo = xv.min() if len(xv) else 0.0
            span = (xv.max() - lo) if len(xv) else 1.0
            mx = lo - 0.12 * (span or 1.0)
            ax.scatter(
                mx + rng.uniform(-0.02, 0.02, miss.sum()) * (span or 1.0),
                s[miss],
                s=5,
                color=MISSING,
                linewidths=0,
                alpha=0.6,
                rasterized=True,
            )
            ax.text(
                mx,
                1.0,
                f"missing\n{miss.mean():.0%}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.5,
                color=TEXT_2,
            )
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.set_title(textwrap.fill(labels.get(f, f), 42), fontsize=9.5)
        ax.set_xlabel(("log10 " if f in log_x else "") + f"value of {f}", fontsize=8)
        ax.set_ylabel("SHAP (log-odds)", fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    _subtitle(
        fig,
        "How the model's push changes with the value of an input",
        "Orange = raises risk, blue = lowers it, gray = value missing. Shows model behaviour, "
        "not cause and effect.",
    )
    return fig


def fig_waterfall(
    codes_frame: pd.DataFrame,
    base: float,
    margin: float,
    title: str,
    subtitle: str,
    show_values: bool = True,
) -> plt.Figure:
    """One transaction: the largest contributions, plus one bar for every other input combined, so
    the bars always add up to (this transaction's score − model average).

    ``show_values=False`` labels each bar with the input's name only, leaving out the transaction's
    own field values (for figures that are published outside the local environment)."""
    apply_style()
    rest = margin - base - float(codes_frame["shap_log_odds"].sum())
    other = pd.DataFrame(
        [{"description": "All other inputs combined", "value": f"{rest:+.2f}", "shap_log_odds": rest}]
    )
    t = pd.concat([codes_frame, other], ignore_index=True).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(t) + 2.2))
    y = np.arange(len(t))
    # after reversing, the "other inputs" bar is the bottom row (position 0): neutral gray
    colors = [MISSING if i == 0 else (ORANGE if v > 0 else BLUE) for i, v in enumerate(t["shap_log_odds"])]
    ax.barh(y, t["shap_log_odds"], color=colors, height=0.62, edgecolor=SURFACE)
    labels = [
        textwrap.fill(d if d == "All other inputs combined" or not show_values else f"{d} = {v}", 58)
        for d, v in zip(t["description"], t["value"], strict=True)
    ]
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, t["shap_log_odds"], strict=True):
        ax.text(
            v,
            yi,
            f" {v:+.2f} " if v > 0 else f" {v:+.2f} ",
            va="center",
            ha="left" if v > 0 else "right",
            fontsize=8,
            color=TEXT,
        )
    lim = float(np.abs(t["shap_log_odds"]).max()) * 1.35
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(
        f"push on the raw (uncalibrated) score, log-odds. Model average {base:+.2f} → this transaction "
        f"{margin:+.2f}"
    )
    _subtitle(fig, title, subtitle)
    return fig
