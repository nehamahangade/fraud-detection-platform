"""Ranking and threshold metrics, bootstrap intervals and a hypothetical cost model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics. PR-AUC is average precision (the primary metric)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "base_rate": float(y.mean()),
        "n": int(len(y)),
    }


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Metrics that need p in [0, 1]."""
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def threshold_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    """Confusion matrix and rates when flagging score >= threshold."""
    y = np.asarray(y).astype(bool)
    flag = np.asarray(score) >= threshold
    tp = int((flag & y).sum())
    fp = int((flag & ~y).sum())
    fn = int((~flag & y).sum())
    tn = int((~flag & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fnr": fn / (fn + tp) if fn + tp else 0.0,
        "alert_rate": float(flag.mean()),
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-frequency bins (robust when most scores are near zero)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="mergesort")
    rows = [
        {"bin": i, "n": len(b), "mean_predicted": float(p[b].mean()), "observed_rate": float(y[b].mean())}
        for i, b in enumerate(np.array_split(order, n_bins))
        if len(b)
    ]
    return pd.DataFrame(rows)


def bootstrap_ci(
    y: np.ndarray,
    score: np.ndarray,
    metric=average_precision_score,
    n_boot: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI over rows (stratified so every resample has both classes)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals[i] = metric(y[idx], s[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# ------------------------------------------------------------------------- cost model


@dataclass(frozen=True)
class CostAssumptions:
    """HYPOTHETICAL costs for comparing thresholds. Not business figures; never 'savings'.

    * Every alert costs ``alert_cost`` (manual review / customer friction), fraud or not.
    * Every missed fraud costs its transaction amount (assumes the full amount is lost).
    """

    alert_cost: float = 10.0
    missed_fraud_cost: str = "transaction_amount"


def hypothetical_cost(
    y: np.ndarray,
    score: np.ndarray,
    amount: np.ndarray,
    threshold: float,
    costs: CostAssumptions = CostAssumptions(),
) -> dict[str, float]:
    y = np.asarray(y).astype(bool)
    flag = np.asarray(score) >= threshold
    amount = np.asarray(amount, dtype=float)
    alert = costs.alert_cost * flag.sum()
    missed = amount[y & ~flag].sum()
    no_model = amount[y].sum()  # reference: flag nothing, every fraud is missed
    return {
        "alert_cost_total": float(alert),
        "missed_fraud_amount": float(missed),
        "total_cost": float(alert + missed),
        "reference_flag_nothing": float(no_model),
        "cost_index_vs_flag_nothing": float((alert + missed) / no_model) if no_model else np.nan,
    }


def threshold_sweep(
    y: np.ndarray,
    score: np.ndarray,
    amount: np.ndarray,
    thresholds: np.ndarray | None = None,
    costs: CostAssumptions = CostAssumptions(),
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.unique(
            np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(score, np.linspace(0.80, 0.999, 60))])
        )
    rows = [
        {**threshold_metrics(y, score, t), **hypothetical_cost(y, score, amount, t, costs)}
        for t in thresholds
    ]
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def choose_threshold(sweep: pd.DataFrame, policy: str = "min_cost", min_precision: float = 0.5) -> float:
    """Pick a threshold from a VALIDATION sweep.

    * ``min_cost``: lowest hypothetical total cost (ties -> higher threshold, fewer alerts).
    * ``max_f1``: highest F1.
    * ``precision_floor``: highest recall with precision >= ``min_precision``.
    """
    if policy == "min_cost":
        best = sweep[sweep["total_cost"] == sweep["total_cost"].min()]
        return float(best["threshold"].max())
    if policy == "max_f1":
        best = sweep[sweep["f1"] == sweep["f1"].max()]
        return float(best["threshold"].max())
    if policy == "precision_floor":
        ok = sweep[sweep["precision"] >= min_precision]
        if ok.empty:
            raise ValueError(f"no threshold reaches precision {min_precision}")
        best = ok[ok["recall"] == ok["recall"].max()]
        return float(best["threshold"].min())
    raise ValueError(f"unknown policy {policy!r}")
