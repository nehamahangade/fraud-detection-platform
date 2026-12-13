"""Model performance on scored traffic once fraud labels have arrived.

Fraud labels are delayed: a chargeback or a confirmed investigation can arrive weeks after the
transaction. A transaction's label is treated as available only when

    TransactionDT <= as_of_dt - label_delay_days * 86400

so performance is never computed from outcomes that would not yet be known at ``as_of_dt``.
Transactions inside the delay window are counted as *pending*. Without any available label,
the result has status ``awaiting_labels`` and no metric values, never estimates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.data import schema
from fraud_detection.evaluation.metrics import (
    expected_calibration_error,
    ranking_metrics,
    threshold_metrics,
)

DAY = 86_400
MIN_POSITIVES = 30  # fewer confirmed frauds than this: metrics are reported as too uncertain


def label_available(dt: pd.Series | np.ndarray, as_of_dt: float, label_delay_days: float) -> np.ndarray:
    return np.asarray(dt) <= as_of_dt - label_delay_days * DAY


def labelled_performance(
    scored: pd.DataFrame,
    threshold: float,
    as_of_dt: float,
    label_delay_days: float,
    min_positives: int = MIN_POSITIVES,
) -> dict:
    """Metrics on the rows whose labels are available at ``as_of_dt``.

    ``scored`` needs TransactionDT and probability; labels in ``isFraud`` (NaN = no label exists).
    """
    seen = scored[scored[schema.TIME_COL] <= as_of_dt]
    out: dict = {
        "as_of_dt": float(as_of_dt),
        "label_delay_days": float(label_delay_days),
        "scored": int(len(seen)),
    }
    if schema.TARGET_COL not in seen.columns or seen[schema.TARGET_COL].isna().all():
        return {**out, "status": "awaiting_labels", "available": 0, "pending": int(len(seen))}
    avail = (
        label_available(seen[schema.TIME_COL], as_of_dt, label_delay_days)
        & seen[schema.TARGET_COL].notna().to_numpy()
    )
    lab = seen[avail]
    out.update(available=int(len(lab)), pending=int(len(seen) - len(lab)))
    if len(lab) == 0:
        return {**out, "status": "awaiting_labels"}
    y = lab[schema.TARGET_COL].to_numpy().astype(int)
    p = lab["probability"].to_numpy(dtype=float)
    out["positives"] = int(y.sum())
    if y.sum() < min_positives or y.sum() == len(y):
        return {**out, "status": "insufficient_labels"}
    out.update(
        status="ok",
        **{k: v for k, v in ranking_metrics(y, p).items() if k != "n"},
        **threshold_metrics(y, p, threshold),
        ece=expected_calibration_error(y, p),
        mean_predicted=float(p.mean()),
        observed_rate=float(y.mean()),
    )
    return out


def performance_by_period(
    scored: pd.DataFrame, threshold: float, period_days: int = 7, min_positives: int = MIN_POSITIVES
) -> pd.DataFrame:
    """Metrics per period of transaction time, for periods whose labels are all available."""
    if schema.TARGET_COL not in scored.columns or scored[schema.TARGET_COL].isna().all():
        return pd.DataFrame()
    day = scored[schema.TIME_COL] // DAY
    start = int(day.min())
    period = (day - start) // period_days
    rows = []
    for k, part in scored.groupby(period):
        res = labelled_performance(part, threshold, float(part[schema.TIME_COL].max()), 0, min_positives)
        res.update(period=int(k), day_from=start + int(k) * period_days, day_to=int(day[part.index].max()))
        rows.append(res)
    return pd.DataFrame(rows)
