"""Data-quality profiling: per-column profiles, duplicates, and missingness structure."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from fraud_detection.data import schema


def profile_columns(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """One row per column: family, dtype, missingness, cardinality, dominance, range."""
    rows = []
    n = len(df)
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        nn = s.dropna()
        vc = nn.value_counts()
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append(
            {
                "column": col,
                "feature_group": schema.feature_group(col),
                "dtype": str(s.dtype),
                "declared_categorical": col in schema.CATEGORICAL_COLS,
                "pct_missing": float(s.isna().mean() * 100) if n else np.nan,
                "n_unique": int(nn.nunique()),
                "top_value": vc.index[0] if len(vc) else None,
                "top_value_share_of_non_missing": float(vc.iloc[0] / len(nn)) if len(vc) else np.nan,
                "min": float(nn.min()) if numeric and len(nn) else np.nan,
                "max": float(nn.max()) if numeric and len(nn) else np.nan,
                "n_negative": int((nn < 0).sum()) if numeric else 0,
            }
        )
    out = pd.DataFrame(rows)
    out["is_constant"] = out["n_unique"] <= 1
    out["is_near_constant"] = out["top_value_share_of_non_missing"] >= 0.99
    return out


def find_duplicate_rows(
    df: pd.DataFrame, ignore: tuple[str, ...] = (schema.ID_COL,), target: str | None = None
) -> pd.DataFrame:
    """Rows identical in every column except ``ignore`` (by default the TransactionID).

    Returns one row per duplicated record with a ``dup_group`` id, so labels within a
    group can be compared. If ``target`` is given it is compared, not matched on.
    """
    match_cols = [c for c in df.columns if c not in ignore and c != target]
    mask = df.duplicated(subset=match_cols, keep=False)
    if not mask.any():
        return pd.DataFrame(columns=["dup_group", *df.columns])
    dups = df.loc[mask].copy()
    key = pd.util.hash_pandas_object(dups[match_cols], index=False)
    dups.insert(0, "dup_group", pd.factorize(key)[0])
    return dups.sort_values(["dup_group", *[c for c in ignore if c in dups]]).reset_index(drop=True)


def summarize_duplicate_groups(dups: pd.DataFrame, target: str = "isFraud") -> pd.DataFrame:
    if dups.empty:
        return pd.DataFrame()
    agg = {"n_rows": (schema.ID_COL, "size"), "transaction_ids": (schema.ID_COL, list)}
    if target in dups:
        agg |= {"labels": (target, list), "labels_agree": (target, lambda s: s.nunique() == 1)}
    return dups.groupby("dup_group").agg(**agg).reset_index()


def missing_pattern_groups(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Group columns that share an identical row-level missingness mask.

    In IEEE-CIS the V columns come in blocks that are missing together; this recovers
    the blocks from the data instead of assuming them.
    """
    sigs = {}
    for c in columns:
        mask = df[c].isna().to_numpy()
        sigs[c] = hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()
    s = pd.Series(sigs)
    groups = []
    for gid, cols in enumerate(s.groupby(s).groups.values()):
        cols = sorted(cols, key=lambda c: columns.index(c))
        groups.append(
            {
                "pattern_id": gid,
                "n_columns": len(cols),
                "pct_missing": float(df[cols[0]].isna().mean() * 100),
                "columns": cols,
            }
        )
    out = pd.DataFrame(groups).sort_values(["n_columns", "pct_missing"], ascending=[False, False])
    return out.reset_index(drop=True)


def redundant_pairs(
    df: pd.DataFrame,
    columns: list[str],
    threshold: float = 0.95,
    max_rows: int = 200_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Pairs of numeric columns with |Pearson r| >= threshold (pairwise-complete rows).

    Uses a reproducible row sample of at most ``max_rows`` to keep it tractable.
    """
    sample = df[columns]
    if len(sample) > max_rows:
        sample = sample.sample(max_rows, random_state=seed)
    corr = sample.astype("float64").corr(min_periods=1000)
    iu = np.triu_indices_from(corr, k=1)
    pairs = pd.DataFrame(
        {"a": corr.index[iu[0]], "b": corr.columns[iu[1]], "r": corr.to_numpy()[iu]}
    ).dropna()
    pairs = pairs[pairs["r"].abs() >= threshold]
    return pairs.sort_values("r", key=np.abs, ascending=False).reset_index(drop=True)
