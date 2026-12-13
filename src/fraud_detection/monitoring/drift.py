"""Data and prediction drift: Population Stability Index, missingness change, schema checks.

PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%), with bins fixed on the REFERENCE data
(deciles of its non-missing values) and missing values as a bin of their own, so a change in
missingness also shows up. Conventional reading, used here as documented thresholds rather
than laws: < 0.10 stable, 0.10-0.25 moderate shift, >= 0.25 major shift.

Drift says the inputs or scores look different from the reference. It does not say the model
has become less accurate: that needs labels (see monitoring.performance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PSI_MODERATE = 0.10
PSI_MAJOR = 0.25
MISSING_DELTA_ALERT = 0.10  # absolute change in missing share that is flagged
EPS = 1e-4  # floor on bin shares so empty bins do not produce infinite PSI
MISSING = "__missing__"
OTHER = "__other__"


def drift_status(psi: float) -> str:
    if not np.isfinite(psi):
        return "unknown"
    if psi >= PSI_MAJOR:
        return "major"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"


def psi_from_shares(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(np.asarray(ref, dtype=float), EPS, None)
    cur = np.clip(np.asarray(cur, dtype=float), EPS, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def numeric_edges(ref: pd.Series, bins: int = 10) -> np.ndarray:
    """Interior bin edges: unique quantiles of the reference's non-missing values."""
    vals = pd.to_numeric(ref, errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return np.array([])
    qs = np.quantile(vals, np.linspace(0, 1, bins + 1)[1:-1])
    return np.unique(qs)


def numeric_shares(s: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Shares per bin (len(edges)+1 value bins, then a missing bin)."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    miss = np.isnan(v)
    idx = np.searchsorted(edges, v[~miss], side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, miss.sum())
    return counts / max(len(v), 1)


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = numeric_edges(ref, bins)
    return psi_from_shares(numeric_shares(ref, edges), numeric_shares(cur, edges))


def categorical_shares(s: pd.Series, categories: list) -> np.ndarray:
    """Shares for the given categories, then 'other' (unseen or rare), then missing."""
    vals = s.astype(object)
    miss = vals.isna()
    known = vals[~miss].isin(categories)
    counts = vals[~miss][known].value_counts()
    shares = [counts.get(c, 0) for c in categories] + [int((~known).sum()), int(miss.sum())]
    return np.asarray(shares, dtype=float) / max(len(s), 1)


def psi_categorical(ref: pd.Series, cur: pd.Series, max_categories: int = 20) -> float:
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    cats = list(ref.dropna().astype(object).value_counts().index[:max_categories])
    return psi_from_shares(categorical_shares(ref, cats), categorical_shares(cur, cats))


def feature_drift(
    ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str], categorical: set[str] | None = None
) -> pd.DataFrame:
    """One row per column: PSI, status, missing share in each frame and the change."""
    categorical = categorical or set()
    rows = []
    for c in columns:
        r, k = ref[c], cur[c]
        psi = psi_categorical(r, k) if c in categorical else psi_numeric(r, k)
        rows.append(
            {
                "feature": c,
                "psi": psi,
                "status": drift_status(psi),
                "missing_ref": float(r.isna().mean()),
                "missing_cur": float(k.isna().mean()),
            }
        )
    out = pd.DataFrame(rows)
    out["missing_delta"] = out["missing_cur"] - out["missing_ref"]
    return out.sort_values("psi", ascending=False, ignore_index=True)


def missingness_change(ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Missing share per column in reference vs current, flagged when |change| >= 10 points."""
    mr = ref[columns].isna().mean()
    mc = cur[columns].isna().mean()
    out = pd.DataFrame({"column": columns, "missing_ref": mr.to_numpy(), "missing_cur": mc.to_numpy()})
    out["delta"] = out["missing_cur"] - out["missing_ref"]
    out["flagged"] = out["delta"].abs() >= MISSING_DELTA_ALERT
    return out.sort_values("delta", key=np.abs, ascending=False, ignore_index=True)


def schema_check(
    frame: pd.DataFrame,
    expected_dtypes: dict[str, object],
    reference_categories: dict[str, set] | None = None,
) -> dict:
    """Compare an incoming frame with the training contract.

    * missing / unexpected columns;
    * columns whose values cannot be read as the training type (e.g. text in a numeric column);
    * for categorical columns, the share of non-missing values never seen in training.
    """
    expected = set(expected_dtypes)
    present = set(frame.columns)
    mismatched = []
    for c in sorted(expected & present):
        dt = expected_dtypes[c]
        if pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt):
            s = frame[c]
            bad = pd.to_numeric(s, errors="coerce").isna() & s.notna()
            if bad.any():
                mismatched.append({"column": c, "expected": str(dt), "bad_values": int(bad.sum())})
    unseen = []
    for c, cats in (reference_categories or {}).items():
        if c not in present:
            continue
        s = frame[c].dropna().astype(str)
        if len(s):
            share = float((~s.isin({str(x) for x in cats})).mean())
            unseen.append({"column": c, "unseen_share": share, "values": int(len(s))})
    return {
        "missing_columns": sorted(expected - present),
        "unexpected_columns": sorted(present - expected),
        "type_mismatches": mismatched,
        "unseen_categories": sorted(unseen, key=lambda d: -d["unseen_share"]),
        "ok": not (expected - present) and not mismatched,
    }


def score_drift(ref_scores: np.ndarray, cur_scores: np.ndarray, threshold: float) -> dict:
    """Shift in the model's calibrated scores and in the share of transactions it flags."""
    ref = pd.Series(np.asarray(ref_scores, dtype=float))
    cur = pd.Series(np.asarray(cur_scores, dtype=float))
    psi = psi_numeric(ref, cur, bins=10)
    return {
        "psi": psi,
        "status": drift_status(psi),
        "n": int(len(cur)),
        "mean_ref": float(ref.mean()),
        "mean_cur": float(cur.mean()),
        "alert_rate_ref": float((ref >= threshold).mean()),
        "alert_rate_cur": float((cur >= threshold).mean()),
    }
