"""Static report figures (matplotlib). One visual system for every EDA chart.

Colours follow a validated categorical order (slot 1 blue, slot 2 orange), a single-hue
blue sequential ramp, and a blue <-> red diverging scale around a neutral gray.
Every function returns a Figure; ``save`` writes it. No function invents data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
NEUTRAL = "#efefef"
SEQ = LinearSegmentedColormap.from_list(
    "fl_seq", ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
DIV = LinearSegmentedColormap.from_list(
    "fl_div", ["#0e3d7e", "#338ced", "#9dc8f7", NEUTRAL, "#f6a5a5", "#ec4647", "#a51e1f"]
)
CLASS_COLORS = {"legitimate": BLUE, "fraud": ORANGE}

pct = PercentFormatter(xmax=1, decimals=0)
pct1 = PercentFormatter(xmax=1, decimals=1)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.labelcolor": TEXT_2,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "axes.axisbelow": True,
        }
    )


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _subtitle(fig: plt.Figure, title: str, subtitle: str | None = None) -> None:
    """Figure title (and optional subtitle) above all axes, offset in inches so they never collide."""
    h = fig.get_figheight()
    top = fig.subplotpars.top + 0.30 / h  # clears axes titles
    title_y = top + (0.32 if subtitle else 0.0) / h
    fig.text(0.01, title_y, title, ha="left", va="bottom", fontsize=13, fontweight="bold", color=TEXT)
    if subtitle:
        fig.text(0.01, top, subtitle, ha="left", va="bottom", fontsize=9, color=TEXT_2)


def _source(fig: plt.Figure, note: str) -> None:
    fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=7.5, color=TEXT_2)


def rate_bars(
    ax,
    table: pd.DataFrame,
    label_col: str,
    base_rate: float | None = None,
    color: str = BLUE,
    show_n: bool = True,
    sort: bool = False,
    n_slots: int | None = None,
) -> None:
    """Horizontal fraud-rate bars with 95% Wilson whiskers and row counts.

    ``n_slots`` fixes the vertical space (in bars) so small multiples share one bar size.
    """
    t = table.sort_values("rate") if sort else table.iloc[::-1]
    y = np.arange(len(t))
    if n_slots is not None and n_slots > len(t):
        ax.set_ylim(len(t) - 0.5 - n_slots, len(t) - 0.5)
    ax.barh(y, t["rate"], color=color, height=0.62, edgecolor=SURFACE, linewidth=1)
    ax.errorbar(
        t["rate"],
        y,
        xerr=[t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]],
        fmt="none",
        ecolor=TEXT,
        elinewidth=0.9,
        capsize=2,
    )
    ax.set_yticks(y, t[label_col].astype(str))
    ax.xaxis.set_major_formatter(pct)
    ax.grid(axis="y", visible=False)
    if base_rate is not None:
        ax.axvline(base_rate, color=TEXT_2, lw=1, ls="--")
    if show_n:
        xmax = float(t["ci_high"].max())
        for yi, (_, r) in zip(y, t.iterrows(), strict=True):
            ax.text(xmax * 1.04, yi, f"n={int(r['n']):,}", va="center", fontsize=7.5, color=TEXT_2)
        ax.set_xlim(0, xmax * 1.32)


# ------------------------------------------------------------------------------ figures


def fig_volume_and_rate(daily: pd.DataFrame, weekly_rate: pd.DataFrame, base_rate: float) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.18}
    )
    for split, color in (("train", BLUE), ("test", ORANGE)):
        d = daily[daily["split"] == split]
        a1.plot(d["day"], d["n"], color=color, lw=1.2)
        a1.text(
            d["day"].iloc[-1] if split == "test" else d["day"].median(),
            d["n"].max() * 1.02,
            f"{split} ({len(d)} days)",
            color=color,
            fontsize=9,
            ha="right" if split == "test" else "center",
            fontweight="bold",
        )
    a1.set_ylabel("transactions / day")
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    w = weekly_rate
    a2.fill_between(w["day_mid"], w["ci_low"], w["ci_high"], color=BLUE, alpha=0.18, lw=0)
    a2.plot(w["day_mid"], w["rate"], color=BLUE, marker="o", ms=3)
    a2.axhline(base_rate, color=TEXT_2, lw=1, ls="--")
    a2.text(
        daily.loc[daily["split"] == "test", "day"].min() + 4,
        base_rate,
        f"overall train rate {base_rate:.2%}",
        va="bottom",
        ha="left",
        fontsize=8,
        color=TEXT_2,
    )
    a2.yaxis.set_major_formatter(pct1)
    a2.set_ylabel("weekly fraud rate (train)")
    a2.set_xlabel("day index (TransactionDT // 86,400; reference date undisclosed)")
    test_start = daily.loc[daily["split"] == "test", "day"].min()
    a2.axvspan(test_start, daily["day"].max(), color=NEUTRAL, lw=0)
    a2.text(
        (test_start + daily["day"].max()) / 2,
        a2.get_ylim()[1] * 0.5,
        "test: no labels",
        ha="center",
        color=TEXT_2,
        fontsize=9,
    )
    _subtitle(
        fig,
        "Transaction volume and fraud rate over time",
        "Train and test are consecutive, non-overlapping periods. Shaded band = 95% Wilson CI.",
    )
    return fig


def fig_amount(df: pd.DataFrame, deciles: pd.DataFrame, base_rate: float) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"wspace": 0.35})
    logamt = np.log10(df["TransactionAmt"].astype("float64"))
    bins = np.linspace(logamt.min(), logamt.max(), 70)
    for lab, name in ((0, "legitimate"), (1, "fraud")):
        a1.hist(
            logamt[df["isFraud"] == lab],
            bins=bins,
            density=True,
            histtype="step",
            lw=2,
            color=CLASS_COLORS[name],
            label=name,
        )
    a1.set_xlabel("TransactionAmt (USD, log scale)")
    a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${10**v:,.0f}" if v >= 0 else f"${10**v:.2f}"))
    a1.set_ylabel("density within class")
    a1.legend(loc="upper right")
    a1.set_title("Amount distribution by class")
    rate_bars(a2, deciles.rename(columns={"amount_bin": "bin"}), "bin", base_rate=base_rate)
    a2.set_title("Fraud rate by amount decile")
    a2.set_xlabel("fraud rate")
    _subtitle(
        fig,
        "Transaction amount",
        f"Densities are normalised within each class (fraud is {base_rate:.1%} of train rows).",
    )
    return fig


def fig_small_multiple_rates(
    tables: dict[str, pd.DataFrame], base_rate: float, ncols: int = 3, title: str = "", subtitle: str = ""
) -> plt.Figure:
    n = len(tables)
    nrows = int(np.ceil(n / ncols))
    heights = [max(len(t) for t in list(tables.values())[r * ncols : (r + 1) * ncols]) for r in range(nrows)]
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.2 * ncols, sum(0.32 * h + 1.1 for h in heights)),
        gridspec_kw={"height_ratios": heights, "wspace": 0.75, "hspace": 0.45},
        squeeze=False,
    )
    for i, (ax, (col, t)) in enumerate(zip(axes.flat, tables.items(), strict=False)):
        rate_bars(ax, t, col, base_rate=base_rate, n_slots=heights[i // ncols])
        ax.set_title(col)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    _subtitle(fig, title, subtitle)
    return fig


def fig_hour(hour_table: pd.DataFrame, base_rate: float) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw={"hspace": 0.15})
    a1.bar(hour_table["rel_hour"], hour_table["n"], color=BLUE, width=0.75, edgecolor=SURFACE)
    a1.set_ylabel("transactions")
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    a2.fill_between(
        hour_table["rel_hour"], hour_table["ci_low"], hour_table["ci_high"], color=BLUE, alpha=0.18, lw=0
    )
    a2.plot(hour_table["rel_hour"], hour_table["rate"], color=BLUE, marker="o", ms=4)
    a2.axhline(base_rate, color=TEXT_2, lw=1, ls="--")
    a2.yaxis.set_major_formatter(pct1)
    a2.set_ylabel("fraud rate")
    a2.set_xlabel("relative hour = (TransactionDT // 3600) mod 24   (offset to clock time unknown)")
    a2.set_xticks(range(0, 24, 2))
    _subtitle(
        fig,
        "Fraud rate by relative hour of day (train)",
        "Volume and rate shown separately; band = 95% Wilson CI.",
    )
    return fig


def fig_identity_by_product(strat: pd.DataFrame, coverage: pd.DataFrame) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.3})
    prods = sorted(strat["ProductCD"].astype(str).unique())
    x = np.arange(len(prods))
    w = 0.38
    for i, (flag, name, color) in enumerate(((0, "no identity", BLUE), (1, "has identity", ORANGE))):
        t = strat[strat["has_identity"] == flag]
        t = t.set_index(t["ProductCD"].astype(str)).reindex(prods)
        xs = x + (i - 0.5) * w
        a1.bar(xs, t["rate"], width=w * 0.92, color=color, label=name, edgecolor=SURFACE)
        ok = t["n"].notna()
        a1.errorbar(
            xs[ok],
            t["rate"][ok],
            yerr=[(t["rate"] - t["ci_low"])[ok], (t["ci_high"] - t["rate"])[ok]],
            fmt="none",
            ecolor=TEXT,
            elinewidth=0.9,
            capsize=2,
        )
    a1.set_xticks(x, prods)
    a1.set_xlabel("ProductCD")
    a1.yaxis.set_major_formatter(pct)
    a1.set_ylabel("fraud rate (train)")
    a1.legend(loc="upper left")
    a1.set_title("Fraud rate by product and identity availability")
    a1.grid(axis="x", visible=False)
    for i, (split, color) in enumerate((("train", BLUE), ("test", ORANGE))):
        t = coverage[coverage["split"] == split]
        t = t.set_index(t["ProductCD"].astype(str)).reindex(prods)
        a2.bar(
            x + (i - 0.5) * w,
            t["pct_with_identity"] / 100,
            width=w * 0.92,
            color=color,
            label=split,
            edgecolor=SURFACE,
        )
    a2.set_xticks(x, prods)
    a2.set_xlabel("ProductCD")
    a2.yaxis.set_major_formatter(pct)
    a2.set_ylabel("share of transactions with identity")
    a2.legend(loc="center right")
    a2.set_title("Identity coverage by product")
    a2.grid(axis="x", visible=False)
    _subtitle(fig, "Identity availability is structured by product", "Whiskers = 95% Wilson CI.")
    return fig


def fig_identity_over_time(train_cov: pd.DataFrame, test_cov: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for d, name, color in ((train_cov, "train", BLUE), (test_cov, "test", ORANGE)):
        ax.plot(d["week"], d["pct_with_identity"] / 100, color=color, marker="o", ms=3)
        ax.text(
            d["week"].iloc[-1],
            d["pct_with_identity"].iloc[-1] / 100,
            f"  {name}",
            color=color,
            va="center",
            fontweight="bold",
        )
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylim(0, None)
    ax.set_xlabel("week index")
    ax.set_ylabel("share with identity")
    _subtitle(fig, "Identity coverage by week")
    return fig


def fig_missing_by_group(missing: pd.DataFrame) -> plt.Figure:
    g = missing.groupby("feature_group")[["pct_missing_train", "pct_missing_test"]].mean()
    g = g.sort_values("pct_missing_train")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(g))
    h = 0.38
    ax.barh(
        y + h / 2, g["pct_missing_train"] / 100, height=h * 0.92, color=BLUE, label="train", edgecolor=SURFACE
    )
    ax.barh(
        y - h / 2, g["pct_missing_test"] / 100, height=h * 0.92, color=ORANGE, label="test", edgecolor=SURFACE
    )
    n_cols = missing.groupby("feature_group").size().reindex(g.index)
    ax.set_yticks(y, [f"{k}  ({n} cols)" for k, n in n_cols.items()])
    ax.xaxis.set_major_formatter(pct)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlabel("mean share of rows missing across the family's columns")
    _subtitle(fig, "Missingness by feature family")
    return fig


def fig_missing_over_time(long: pd.DataFrame, test_start_week: int) -> plt.Figure:
    piv = long.pivot(index="feature_group", columns="week", values="pct_missing")
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    # contiguous week axis: the train->test gap appears as blank columns instead of being skipped
    piv = piv.reindex(columns=range(int(piv.columns.min()), int(piv.columns.max()) + 1))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    im = ax.imshow(piv.to_numpy() / 100, aspect="auto", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(piv)), piv.index)
    xt = np.arange(0, piv.shape[1], 4)
    ax.set_xticks(xt, piv.columns[xt])
    ax.set_xlabel("week index")
    ax.grid(False)
    if test_start_week in list(piv.columns):
        xi = list(piv.columns).index(test_start_week)
        ax.axvline(xi - 0.5, color=TEXT, lw=1.2)
        ax.text(xi, -0.8, " test starts", fontsize=8, color=TEXT, va="bottom")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, format=pct)
    cb.outline.set_visible(False)
    _subtitle(
        fig,
        "Missingness by feature family over time (train → test)",
        "Mean % missing per family per week; structural shifts show as vertical changes.",
    )
    return fig


def fig_univariate(screen: pd.DataFrame, top: int = 25) -> plt.Figure:
    t = screen.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.28 * top + 1.4))
    y = np.arange(len(t))
    vals = t[["auc_abs", "missing_indicator_auc_abs"]]
    ax.barh(
        y,
        vals["auc_abs"].fillna(0.5) - 0.5,
        left=0.5,
        color=BLUE,
        height=0.62,
        edgecolor=SURFACE,
        label="value AUC",
    )
    ax.scatter(
        vals["missing_indicator_auc_abs"], y, color=ORANGE, s=22, zorder=3, label="missing-indicator AUC"
    )
    ax.set_yticks(
        y, [f"{c}{' *' if cat else ''}" for c, cat in zip(t["column"], t["is_categorical"], strict=True)]
    )
    ax.set_xlim(0.5, max(0.8, float(np.nanmax(vals.to_numpy())) + 0.02))
    ax.axvline(0.5, color=TEXT_2, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("single-feature ROC-AUC (direction-free; 0.5 = no signal)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    _subtitle(
        fig,
        f"Strongest single features (top {top}) — leakage screen",
        "* categorical: encoded by in-sample fraud rate, so optimistic.",
    )
    return fig


def fig_corr(corr: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(corr.to_numpy(), cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            if i != j and abs(v) >= 0.9:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=SURFACE if abs(v) > 0.6 else TEXT,
                )
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    _subtitle(fig, title, "Pearson r on pairwise-complete rows; |r| ≥ 0.90 annotated.")
    return fig


def fig_entity_overlap(overlap: pd.DataFrame) -> plt.Figure:
    metrics = {
        "pct_eval_rows_entity_seen_in_train": "eval rows: entity seen in train",
        "pct_eval_fraud_entity_seen_in_train": "eval fraud: entity seen in train",
        "pct_eval_fraud_entity_had_train_fraud": "eval fraud: entity had fraud in train",
    }
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    y = np.arange(len(metrics))
    h = 0.38
    for i, (_, r) in enumerate(overlap.iterrows()):
        color = BLUE if i == 0 else ORANGE
        vals = [r[k] / 100 for k in metrics]
        ax.barh(y + (0.5 - i) * h, vals, height=h * 0.92, color=color, label=r["split"], edgecolor=SURFACE)
        for yi, v in zip(y + (0.5 - i) * h, vals, strict=True):
            ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, list(metrics.values()))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, 1.08)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    _subtitle(
        fig,
        "Entity overlap between training and evaluation rows",
        "Proxy entity = card1 | addr1 | (day − D1), a heuristic. Higher = more room to memorise entities.",
    )
    return fig


def fig_windows(ws: pd.DataFrame, base_rate: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 2.8))
    t = ws.rename(columns={"fraud_rate": "rate"}).assign(
        label=lambda d: (
            d["window"] + "  (days " + d["day_min"].astype(str) + "–" + d["day_max"].astype(str) + ")"
        )
    )
    rate_bars(ax, t, "label", base_rate=base_rate)
    ax.set_xlabel("fraud rate")
    _subtitle(fig, "Planned temporal windows (70 / 15 / 15 by time)")
    return fig


def fig_psi(psi: pd.DataFrame, top: int = 20) -> plt.Figure:
    """Top shifted features. TransactionDT is excluded: train and test occupy disjoint time
    ranges by design, so its PSI is large by construction and would hide everything else."""
    dt = psi.loc[psi["column"] == "TransactionDT", "psi"]
    t = psi[psi["column"] != "TransactionDT"].head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.28 * top + 1.4))
    y = np.arange(len(t))
    ax.barh(y, t["psi"], color=BLUE, height=0.62, edgecolor=SURFACE)
    ax.set_yticks(y, t["column"])
    for v, ls in ((0.1, ":"), (0.25, "--")):
        ax.axvline(v, color=TEXT_2, lw=1, ls=ls)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("population stability index, train → test (0.1 moderate, 0.25 large)")
    note = f" TransactionDT (PSI {dt.iloc[0]:.1f}, disjoint by design) not shown." if len(dt) else ""
    _subtitle(
        fig,
        f"Largest train → test distribution shifts (top {top})",
        "Feature distributions only; no labels used." + note,
    )
    return fig
