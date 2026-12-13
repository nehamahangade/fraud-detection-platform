"""Exploratory analysis functions. Fraud rates are computed on labelled (train) data only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.analysis.stats import rate_table, wilson_interval
from fraud_detection.data import schema

SECONDS_PER_DAY = 86_400


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Relative calendar columns derived from TransactionDT.

    The reference datetime is undisclosed, so ``rel_hour`` and ``rel_weekday`` are
    positions within a 24-hour / 7-day cycle with an UNKNOWN offset: their shape is
    meaningful, their absolute labels are not.
    """
    out = df.copy()
    dt = out[schema.TIME_COL].astype("int64")
    out["day"] = dt // SECONDS_PER_DAY
    out["week"] = out["day"] // 7
    out["rel_hour"] = (dt // 3600) % 24
    out["rel_weekday"] = out["day"] % 7
    return out


def labelled_only(df: pd.DataFrame) -> pd.DataFrame:
    if schema.TARGET_COL not in df.columns:
        raise ValueError("fraud-rate analysis requires labelled data; the test split has no labels")
    return df


# ----------------------------------------------------------------------------- volume/time


def daily_volume(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Transactions per day for both splits; fraud counts/rate for train only."""
    tr = train.groupby("day").agg(n=(schema.ID_COL, "size"), fraud=(schema.TARGET_COL, "sum"))
    tr["split"] = "train"
    tr["fraud_rate"] = tr["fraud"] / tr["n"]
    te = test.groupby("day").agg(n=(schema.ID_COL, "size"))
    te["split"] = "test"
    te["fraud"] = np.nan
    te["fraud_rate"] = np.nan
    return pd.concat([tr, te]).reset_index()


def temporal_windows(
    df: pd.DataFrame,
    fractions: tuple[float, ...] = (0.70, 0.15, 0.15),
    names: tuple[str, ...] = ("train", "validation", "holdout"),
) -> pd.Series:
    """Assign each row of a TransactionDT-sorted frame to consecutive time windows by row share.

    Ties at a boundary stay in the earlier window so no TransactionDT spans two windows.
    """
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    dt = df[schema.TIME_COL].to_numpy()
    if np.any(np.diff(dt) < 0):
        raise ValueError("frame must be sorted by TransactionDT")
    n = len(dt)
    labels = np.empty(n, dtype=object)
    start = 0
    for k, c in enumerate(np.cumsum(fractions)[:-1]):
        end = max(int(c * n + 0.5), start + 1)
        while end < n and dt[end] == dt[end - 1]:  # keep a tied TransactionDT in one window
            end += 1
        labels[start:end] = names[k]
        start = end
    if start >= n:
        raise ValueError("not enough distinct TransactionDT values for every window to be non-empty")
    labels[start:] = names[-1]
    return pd.Series(labels, index=df.index, name="window")


def window_summary(df: pd.DataFrame, window: pd.Series) -> pd.DataFrame:
    labelled_only(df)
    g = df.groupby(window, sort=False).agg(
        n=(schema.ID_COL, "size"),
        fraud=(schema.TARGET_COL, "sum"),
        dt_min=(schema.TIME_COL, "min"),
        dt_max=(schema.TIME_COL, "max"),
        day_min=("day", "min"),
        day_max=("day", "max"),
    )
    g["fraud_rate"] = g["fraud"] / g["n"]
    g["ci_low"], g["ci_high"] = wilson_interval(g["fraud"].to_numpy(), g["n"].to_numpy())
    return g.reset_index()


# ---------------------------------------------------------------------------------- amount


def amount_by_class(df: pd.DataFrame) -> pd.DataFrame:
    labelled_only(df)
    q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    out = df.groupby(schema.TARGET_COL)[schema.AMOUNT_COL].describe(percentiles=q)
    return out.rename(index={0: "legitimate", 1: "fraud"})


def amount_decile_rates(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    labelled_only(df)
    bins = pd.qcut(df[schema.AMOUNT_COL], n_bins, duplicates="drop")
    t = rate_table(df.assign(amount_bin=bins.astype(str)), "amount_bin")
    order = {str(c): i for i, c in enumerate(bins.cat.categories)}
    return t.sort_values("amount_bin", key=lambda s: s.map(order)).reset_index(drop=True)


def amount_precision(df: pd.DataFrame) -> pd.DataFrame:
    """Decimal structure of amounts: whole-dollar, 2-decimal, >2-decimal (e.g. FX-converted)."""
    labelled_only(df)
    cents = np.round(df[schema.AMOUNT_COL].astype("float64") * 1000).astype("int64")
    kind = np.select(
        [cents % 1000 == 0, cents % 10 == 0], ["whole_amount", "two_decimals"], "more_than_two_decimals"
    )
    return rate_table(df.assign(amount_precision=kind), "amount_precision")


# -------------------------------------------------------------------------------- identity


def identity_coverage(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in (("train", train), ("test", test)):
        rows.append(
            {
                "split": name,
                "n": len(d),
                "with_identity": int(d["has_identity"].sum()),
                "pct_with_identity": float(d["has_identity"].mean() * 100),
            }
        )
    return pd.DataFrame(rows)


def identity_coverage_by(train: pd.DataFrame, test: pd.DataFrame, by: str) -> pd.DataFrame:
    """Identity coverage per category, both splits (no labels used)."""
    parts = []
    for name, d in (("train", train), ("test", test)):
        g = d.groupby(by, dropna=False)["has_identity"].agg(n="size", pct_with_identity="mean")
        g["pct_with_identity"] *= 100
        g["split"] = name
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True)


def identity_fraud_stratified(df: pd.DataFrame, stratum: str = "ProductCD") -> dict:
    """Is the identity/no-identity fraud gap explained by ``stratum`` mix?

    Returns the stratum x has_identity rate table, the crude rates, and the no-identity
    rate directly standardised to the with-identity group's stratum mix (only strata
    present in both groups contribute).
    """
    labelled_only(df)
    table = rate_table(df, [stratum, "has_identity"])
    crude = rate_table(df, "has_identity")
    piv_n = table.pivot(index=stratum, columns="has_identity", values="n").fillna(0)
    piv_r = table.pivot(index=stratum, columns="has_identity", values="rate")
    both = piv_n.index[(piv_n.get(0, 0) > 0) & (piv_n.get(1, 0) > 0)]
    std = None
    if len(both):
        w = piv_n.loc[both, 1] / piv_n.loc[both, 1].sum()
        std = {
            "strata_in_both_groups": list(map(str, both)),
            "share_of_identity_rows_in_shared_strata": float(piv_n.loc[both, 1].sum() / piv_n[1].sum()),
            "share_of_no_identity_rows_in_shared_strata": float(piv_n.loc[both, 0].sum() / piv_n[0].sum()),
            "with_identity_rate_in_shared_strata": float((w * piv_r.loc[both, 1]).sum()),
            "no_identity_rate_standardised_to_identity_mix": float((w * piv_r.loc[both, 0]).sum()),
        }
    return {"by_stratum": table, "crude": crude, "standardised": std}


def identity_coverage_over_time(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("week")["has_identity"].agg(n="size", pct_with_identity="mean").reset_index()
    g["pct_with_identity"] *= 100
    return g


# ---------------------------------------------------------------------------- missingness


def missingness_by_group_and_split(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    cols = [
        c for c in train.columns if c in test.columns and schema.feature_group(c) not in ("key", "engineered")
    ]
    rows = []
    for c in cols:
        rows.append(
            {
                "column": c,
                "feature_group": schema.feature_group(c),
                "pct_missing_train": float(train[c].isna().mean() * 100),
                "pct_missing_test": float(test[c].isna().mean() * 100),
            }
        )
    out = pd.DataFrame(rows)
    out["delta_pct_points"] = out["pct_missing_test"] - out["pct_missing_train"]
    return out


def missingness_over_time(df: pd.DataFrame, period: str = "week") -> pd.DataFrame:
    """Mean % missing per feature family per period (long format)."""
    cols = [c for c in df.columns if schema.feature_group(c) not in ("key", "engineered")]
    groups = pd.Series({c: schema.feature_group(c) for c in cols})
    miss = df[cols].isna().groupby(df[period]).mean() * 100
    long = miss.T.groupby(groups).mean().T
    return long.reset_index().melt(id_vars=period, var_name="feature_group", value_name="pct_missing")


def missing_vs_present_rates(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Fraud rate when each column is missing vs present (train only)."""
    labelled_only(df)
    y = df[schema.TARGET_COL]
    rows = []
    for c in columns:
        m = df[c].isna()
        if 0 < m.mean() < 1:
            rows.append(
                {
                    "column": c,
                    "feature_group": schema.feature_group(c),
                    "n_missing": int(m.sum()),
                    "pct_missing": float(m.mean() * 100),
                    "fraud_rate_when_missing": float(y[m].mean()),
                    "fraud_rate_when_present": float(y[~m].mean()),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["rate_ratio_missing_vs_present"] = out["fraud_rate_when_missing"] / out["fraud_rate_when_present"]
    return out
