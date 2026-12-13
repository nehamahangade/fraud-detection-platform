"""Drift, missingness, schema and delayed-label performance monitoring, on known inputs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.evaluation.metrics import ranking_metrics, threshold_metrics
from fraud_detection.monitoring.drift import (
    EPS,
    categorical_shares,
    drift_status,
    feature_drift,
    missingness_change,
    numeric_edges,
    numeric_shares,
    psi_categorical,
    psi_from_shares,
    psi_numeric,
    schema_check,
    score_drift,
)
from fraud_detection.monitoring.performance import DAY, labelled_performance, performance_by_period


# ------------------------------------------------------------------ PSI
def test_psi_from_shares_matches_hand_computation():
    ref, cur = np.array([0.5, 0.5]), np.array([0.8, 0.2])
    want = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    assert psi_from_shares(ref, cur) == pytest.approx(want)
    assert psi_from_shares(ref, ref) == 0.0


def test_psi_empty_bin_is_finite():
    assert np.isfinite(psi_from_shares(np.array([1.0, 0.0]), np.array([0.0, 1.0])))
    assert EPS > 0


def test_psi_numeric_same_distribution_is_near_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=20_000))
    b = pd.Series(rng.normal(size=20_000))
    assert psi_numeric(a, b) < 0.01
    assert psi_numeric(a, b + 1.0) > 0.25


def test_numeric_bins_are_reference_deciles_with_a_missing_bin():
    ref = pd.Series(np.arange(100, dtype=float))
    edges = numeric_edges(ref, bins=10)
    assert len(edges) == 9
    shares = numeric_shares(pd.Series([np.nan, np.nan, 0.0, 99.0]), edges)
    assert len(shares) == 11
    assert shares[-1] == pytest.approx(0.5)  # half missing
    assert shares.sum() == pytest.approx(1.0)


def test_missingness_change_alone_moves_psi():
    ref = pd.Series(np.r_[np.arange(900.0), [np.nan] * 100])
    cur = pd.Series(np.r_[np.arange(900.0), [np.nan] * 600])
    assert psi_numeric(ref, cur) > 0.25


def test_categorical_psi_counts_unseen_values_as_other():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 50 + ["z"] * 50)  # "z" never seen
    shares = categorical_shares(cur, ["a", "b"])
    assert list(shares) == [0.5, 0.0, 0.5, 0.0]  # a, b, other, missing
    assert psi_categorical(ref, cur) > 1.0
    assert psi_categorical(ref, ref) == 0.0


@pytest.mark.parametrize(
    ("psi", "status"),
    [
        (0.0, "stable"),
        (0.0999, "stable"),
        (0.1, "moderate"),
        (0.2499, "moderate"),
        (0.25, "major"),
        (float("nan"), "unknown"),
    ],
)
def test_drift_status_thresholds(psi, status):
    assert drift_status(psi) == status


def test_feature_drift_table():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(size=5000), "c": rng.choice(["a", "b"], 5000)})
    cur = pd.DataFrame({"x": rng.normal(size=5000) + 2, "c": rng.choice(["a", "b"], 5000)})
    out = feature_drift(ref, cur, ["x", "c"], categorical={"c"})
    assert list(out["feature"]) == ["x", "c"]  # sorted by PSI
    assert out.loc[0, "status"] == "major"
    assert out.loc[1, "status"] == "stable"
    assert {"missing_ref", "missing_cur", "missing_delta"} <= set(out.columns)


def test_missingness_change_flags_ten_points():
    ref = pd.DataFrame({"a": [1.0] * 100, "b": [1.0] * 100})
    cur = pd.DataFrame({"a": [np.nan] * 15 + [1.0] * 85, "b": [np.nan] * 5 + [1.0] * 95})
    out = missingness_change(ref, cur, ["a", "b"]).set_index("column")
    assert out.loc["a", "delta"] == pytest.approx(0.15) and bool(out.loc["a", "flagged"])
    assert not bool(out.loc["b", "flagged"])


# ---------------------------------------------------------------- schema
def test_schema_check_reports_columns_types_and_unseen_categories():
    expected = {"amt": np.dtype("float64"), "cat": np.dtype("O"), "gone": np.dtype("float64")}
    frame = pd.DataFrame({"amt": [1.0, "oops", None], "cat": ["x", "y", "new"], "extra": [1, 2, 3]})
    out = schema_check(frame, expected, {"cat": {"x", "y"}})
    assert out["missing_columns"] == ["gone"]
    assert out["unexpected_columns"] == ["extra"]
    assert out["type_mismatches"] == [{"column": "amt", "expected": "float64", "bad_values": 1}]
    assert out["unseen_categories"][0]["unseen_share"] == pytest.approx(1 / 3)
    assert out["ok"] is False


def test_schema_check_passes_a_conforming_frame():
    expected = {"amt": np.dtype("float64")}
    assert schema_check(pd.DataFrame({"amt": [1.0, None]}), expected)["ok"] is True


# ---------------------------------------------------------- score drift
def test_score_drift_alert_rates_and_stability():
    rng = np.random.default_rng(2)
    ref = rng.beta(1, 20, 20_000)
    same = score_drift(ref, rng.beta(1, 20, 20_000), threshold=0.1)
    assert same["status"] == "stable"
    assert same["alert_rate_ref"] == pytest.approx((ref >= 0.1).mean())
    shifted = score_drift(ref, rng.beta(2, 5, 20_000), threshold=0.1)
    assert shifted["status"] == "major"
    assert shifted["alert_rate_cur"] > same["alert_rate_cur"]


# ---------------------------------------------------- delayed labels
def _scored(n=4000, seed=3, days=40):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(0.05 + 0.5 * y + rng.normal(0, 0.15, n), 0, 1)
    dt = np.sort(rng.integers(0, days * DAY, n))
    return pd.DataFrame({schema.TIME_COL: dt, "probability": p, schema.TARGET_COL: y})


def test_no_label_column_means_awaiting_labels_without_metrics():
    df = _scored().drop(columns=schema.TARGET_COL)
    out = labelled_performance(df, 0.3, as_of_dt=40 * DAY, label_delay_days=0)
    assert out["status"] == "awaiting_labels"
    assert "pr_auc" not in out and out["pending"] == len(df)


def test_all_labels_inside_the_delay_window_are_pending():
    df = _scored(days=10)
    out = labelled_performance(df, 0.3, as_of_dt=10 * DAY, label_delay_days=30)
    assert out["status"] == "awaiting_labels" and out["available"] == 0 and "pr_auc" not in out


def test_delay_uses_only_matured_labels_and_matches_direct_metrics():
    df = _scored()
    as_of, delay = 40 * DAY, 15
    out = labelled_performance(df, 0.3, as_of_dt=as_of, label_delay_days=delay)
    mature = df[df[schema.TIME_COL] <= as_of - delay * DAY]
    assert out["status"] == "ok"
    assert out["available"] == len(mature) and out["pending"] == len(df) - len(mature)
    want = ranking_metrics(mature[schema.TARGET_COL], mature["probability"])
    assert out["pr_auc"] == pytest.approx(want["pr_auc"])
    tm = threshold_metrics(mature[schema.TARGET_COL], mature["probability"], 0.3)
    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (tm["tp"], tm["fp"], tm["fn"], tm["tn"])


def test_rows_after_as_of_are_not_counted():
    df = _scored()
    out = labelled_performance(df, 0.3, as_of_dt=20 * DAY, label_delay_days=0)
    assert out["scored"] == int((df[schema.TIME_COL] <= 20 * DAY).sum())


def test_too_few_positives_is_reported_not_estimated():
    df = _scored()
    df[schema.TARGET_COL] = 0
    df.loc[df.index[:5], schema.TARGET_COL] = 1
    out = labelled_performance(df, 0.3, as_of_dt=40 * DAY, label_delay_days=0)
    assert out["status"] == "insufficient_labels" and "pr_auc" not in out


def test_unlabelled_rows_are_pending_even_when_mature():
    df = _scored()
    df[schema.TARGET_COL] = df[schema.TARGET_COL].astype(float)
    df.loc[df.index[:100], schema.TARGET_COL] = np.nan
    out = labelled_performance(df, 0.3, as_of_dt=40 * DAY, label_delay_days=0)
    assert out["pending"] == 100


def test_performance_by_period_covers_every_row_once():
    df = _scored()
    out = performance_by_period(df, 0.3, period_days=7)
    assert out["scored"].sum() == len(df)
    assert set(out["status"]) <= {"ok", "insufficient_labels"}
    assert performance_by_period(df.drop(columns=schema.TARGET_COL), 0.3).empty
