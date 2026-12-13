"""Audit for target leakage and future-information leakage before any model is built.

Three questions:
1. Does any single raw column (nearly) encode the label?            -> univariate_screen
2. Can information from the future reach a training row?            -> time_separation, d_column_audit
3. Do labelled entities straddle the split, so a model can memorise -> entity_overlap
   entities rather than learn fraud patterns?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.analysis.stats import univariate_auc
from fraud_detection.data import schema


def univariate_screen(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    y = df[schema.TARGET_COL]
    rows = [
        {"column": c, "feature_group": schema.feature_group(c), **univariate_auc(df[c], y)} for c in columns
    ]
    out = pd.DataFrame(rows)
    out["best_auc_abs"] = out[["auc_abs", "missing_indicator_auc_abs"]].max(axis=1)
    return out.sort_values("best_auc_abs", ascending=False).reset_index(drop=True)


def time_separation(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    tr_min, tr_max = int(train[schema.TIME_COL].min()), int(train[schema.TIME_COL].max())
    te_min, te_max = int(test[schema.TIME_COL].min()), int(test[schema.TIME_COL].max())
    return {
        "train_dt_min": tr_min,
        "train_dt_max": tr_max,
        "test_dt_min": te_min,
        "test_dt_max": te_max,
        "gap_seconds": te_min - tr_max,
        "gap_days": (te_min - tr_max) / 86_400,
        "overlap": te_min <= tr_max,
        "train_ids_overlap_test_ids": bool(
            np.intersect1d(train[schema.ID_COL].to_numpy(), test[schema.ID_COL].to_numpy()).size
        ),
        "train_sorted_by_id_and_time_agree": bool(
            train.sort_values(schema.ID_COL)[schema.TIME_COL].is_monotonic_increasing
        ),
    }


def d_column_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Range of the D (timedelta) columns. Negative deltas would mean 'time until a later
    event' and need care; this reports them rather than assuming either way."""
    rows = []
    for c in schema.D_COLS:
        s = df[c]
        rows.append(
            {
                "column": c,
                "pct_missing": float(s.isna().mean() * 100),
                "min": float(s.min()),
                "median": float(s.median()),
                "max": float(s.max()),
                "n_negative": int((s < 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def proxy_entity_key(df: pd.DataFrame) -> pd.Series:
    """Heuristic client key: card1 | addr1 | (day - D1).

    D1 behaves like 'days since the card/account was first seen', so day - D1 is roughly
    constant for one account. This is a community heuristic used here ONLY to measure
    leakage risk; it is not a verified customer identifier. Rows missing any component get
    no key (NA) rather than being pooled into a shared '<NA>' bucket.
    """
    day = (df[schema.TIME_COL] // 86_400).astype("int64")
    anchor = (day - df["D1"]).round()
    parts = [df["card1"], df["addr1"], anchor]
    complete = np.logical_and.reduce([p.notna().to_numpy() for p in parts])
    key = (
        df["card1"].astype("Int64").astype(str)
        + "|"
        + df["addr1"].astype("Int64").astype(str)
        + "|"
        + anchor.astype("Int64").astype(str)
    )
    return key.where(complete, pd.NA)


def entity_label_concentration(df: pd.DataFrame, key: pd.Series) -> dict:
    """How clustered fraud labels are within proxy entities."""
    has = key.notna()
    y = df.loc[has, schema.TARGET_COL]
    g = y.groupby(key[has]).agg(["size", "sum"])
    multi = g[g["size"] >= 2]
    with_fraud = multi[multi["sum"] > 0]
    return {
        "pct_rows_with_key": float(has.mean() * 100),
        "n_entities": int(len(g)),
        "n_entities_with_2plus_txns": int(len(multi)),
        "entities_2plus_with_any_fraud": int(len(with_fraud)),
        "share_fraud_txns_in_entities_2plus": float(multi["sum"].sum() / y.sum()),
        "within_entity_fraud_share_mean": float((with_fraud["sum"] / with_fraud["size"]).mean()),
        "share_entities_with_fraud_that_are_all_fraud": float(
            (with_fraud["sum"] == with_fraud["size"]).mean()
        ),
    }


def entity_overlap(df: pd.DataFrame, key: pd.Series, is_eval: pd.Series) -> dict:
    """For eval-window fraud: how often was the same proxy entity already seen (and seen
    as fraud) in the training rows? High values mean a model can score fraud by memorising
    entities, and evaluation will overstate performance on genuinely new fraud."""
    has = key.notna()
    y = df[schema.TARGET_COL].astype(bool)
    key, is_eval, y = key[has], is_eval[has], y[has]
    train_keys = set(key[~is_eval])
    train_fraud_keys = set(key[~is_eval & y])
    ev_fraud = key[is_eval & y]
    ev_all = key[is_eval]
    return {
        "eval_rows": int(is_eval.sum()),
        "eval_fraud_rows": int(len(ev_fraud)),
        "pct_eval_rows_entity_seen_in_train": float(ev_all.isin(train_keys).mean() * 100),
        "pct_eval_fraud_entity_seen_in_train": float(ev_fraud.isin(train_keys).mean() * 100),
        "pct_eval_fraud_entity_had_train_fraud": float(ev_fraud.isin(train_fraud_keys).mean() * 100),
    }


def compare_split_overlap(
    df: pd.DataFrame, key: pd.Series, holdout_frac: float = 0.15, seed: int = 42
) -> pd.DataFrame:
    """Entity overlap for a temporal holdout (last ``holdout_frac`` by time) vs a random one."""
    n = len(df)
    order = df[schema.TIME_COL].rank(method="first").to_numpy()
    temporal = pd.Series(order > n * (1 - holdout_frac), index=df.index)
    rng = np.random.default_rng(seed)
    random = pd.Series(rng.random(n) < holdout_frac, index=df.index)
    pct = f"{holdout_frac:.0%}"
    rows = [
        {"split": f"temporal (last {pct} by time)", **entity_overlap(df, key, temporal)},
        {"split": f"random {pct}", **entity_overlap(df, key, random)},
    ]
    return pd.DataFrame(rows)
