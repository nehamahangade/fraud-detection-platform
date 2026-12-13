"""Small statistical helpers used across the EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def wilson_interval(successes: np.ndarray | float, n: np.ndarray | float, z: float = 1.96):
    """Wilson score interval for a binomial proportion. Returns (low, high); NaN where n == 0."""
    s = np.asarray(successes, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = s / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    low, high = centre - half, centre + half
    low = np.where(n > 0, np.clip(low, 0.0, 1.0), np.nan)
    high = np.where(n > 0, np.clip(high, 0.0, 1.0), np.nan)
    return low, high


def rate_table(
    df: pd.DataFrame,
    by: str | list[str],
    target: str = "isFraud",
    min_count: int = 0,
    top_n: int | None = None,
    dropna: bool = False,
) -> pd.DataFrame:
    """Count, positives, rate and 95% Wilson CI of ``target`` per group.

    Missing values form their own group ("<missing>") unless ``dropna``; missingness is
    often informative in this dataset. Groups below ``min_count`` are folded into "<other>".
    """
    keys = [by] if isinstance(by, str) else list(by)
    work = df[keys + [target]].copy()
    if not dropna:
        for k in keys:
            if work[k].isna().any():
                work[k] = work[k].astype(object).where(work[k].notna(), "<missing>")
    g = work.groupby(keys, dropna=dropna, observed=True)[target].agg(n="size", positives="sum")
    g = g.reset_index()
    if len(keys) == 1 and (min_count or top_n):
        g = g.sort_values("n", ascending=False)
        keep = g["n"] >= min_count
        if top_n is not None:
            keep &= np.arange(len(g)) < top_n
        if (~keep).any():
            other = pd.DataFrame(
                {
                    keys[0]: ["<other>"],
                    "n": [g.loc[~keep, "n"].sum()],
                    "positives": [g.loc[~keep, "positives"].sum()],
                }
            )
            g = pd.concat([g[keep], other], ignore_index=True)
    g["positives"] = g["positives"].astype(int)
    g["rate"] = g["positives"] / g["n"]
    g["ci_low"], g["ci_high"] = wilson_interval(g["positives"].to_numpy(), g["n"].to_numpy())
    g["share_of_rows"] = g["n"] / g["n"].sum()
    return g.reset_index(drop=True)


def univariate_auc(x: pd.Series, y: pd.Series) -> dict:
    """Ranking power of one feature on its own, computed on non-missing rows.

    Returns the raw AUC, the direction-free AUC (max(auc, 1-auc)), the AUC of the
    missing-indicator, and coverage. Categorical/object features are encoded by their
    in-sample category order, so their AUC is an optimistic upper bound and is flagged.
    """
    y = y.astype(int)
    present = x.notna()
    out = {
        "coverage": float(present.mean()),
        "auc": np.nan,
        "auc_abs": np.nan,
        "missing_indicator_auc_abs": np.nan,
        "is_categorical": False,
    }
    if present.any() and y[present].nunique() == 2:
        xv = x[present]
        if not pd.api.types.is_numeric_dtype(xv):
            out["is_categorical"] = True
            xv = xv.astype(str).map(y[present].groupby(xv.astype(str)).mean())
        if xv.nunique() > 1:
            auc = roc_auc_score(y[present], xv.astype(float))
            out["auc"], out["auc_abs"] = float(auc), float(max(auc, 1 - auc))
    if 0 < present.mean() < 1:
        m_auc = roc_auc_score(y, present.astype(int))
        out["missing_indicator_auc_abs"] = float(max(m_auc, 1 - m_auc))
    return out


def population_stability_index(
    expected: pd.Series, actual: pd.Series, bins: int = 10, eps: float = 1e-4
) -> float:
    """PSI between a reference (expected) and comparison (actual) distribution.

    Numeric features use quantile bins of the reference; missing values are their own bin.
    Non-numeric features use categories (rare ones grouped). Common reading: <0.1 stable,
    0.1-0.25 moderate shift, >0.25 large shift.
    """
    if pd.api.types.is_numeric_dtype(expected) and expected.nunique() > bins:
        qs = np.unique(np.nanquantile(expected.dropna(), np.linspace(0, 1, bins + 1)))
        edges = np.concatenate(([-np.inf], qs[1:-1], [np.inf]))
        e = pd.cut(expected, edges).astype(str).where(expected.notna(), "<missing>")
        a = pd.cut(actual, edges).astype(str).where(actual.notna(), "<missing>")
    else:
        e = expected.astype(object).where(expected.notna(), "<missing>").astype(str)
        a = actual.astype(object).where(actual.notna(), "<missing>").astype(str)
        top = e.value_counts().index[:50]
        e = e.where(e.isin(top), "<other>")
        a = a.where(a.isin(top), "<other>")
    ep = e.value_counts(normalize=True)
    ap = a.value_counts(normalize=True)
    idx = ep.index.union(ap.index)
    ep = ep.reindex(idx, fill_value=0).to_numpy() + eps
    ap = ap.reindex(idx, fill_value=0).to_numpy() + eps
    return float(np.sum((ap - ep) * np.log(ap / ep)))
