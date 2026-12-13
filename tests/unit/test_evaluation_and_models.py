"""Metrics, hypothetical cost, threshold choice, calibration and model pipelines.

Inputs are SYNTHETIC TEST FIXTURES that exercise code paths; they are not model results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.evaluation.calibration import ScoreCalibrator, compare_calibrators
from fraud_detection.evaluation.metrics import (
    CostAssumptions,
    bootstrap_ci,
    choose_threshold,
    expected_calibration_error,
    hypothetical_cost,
    ranking_metrics,
    threshold_metrics,
    threshold_sweep,
)
from fraud_detection.models.zoo import ModelConfig, build_pipeline, fit_pipeline, predict_score


def test_threshold_metrics_confusion_matrix():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.05])
    m = threshold_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["fpr"] == pytest.approx(1 / 3) and m["fnr"] == 0.5


def test_ranking_metrics_perfect_ranking():
    m = ranking_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["pr_auc"] == 1.0 and m["roc_auc"] == 1.0 and m["base_rate"] == 0.5


def test_hypothetical_cost_arithmetic():
    y = np.array([1, 1, 0])
    s = np.array([0.9, 0.1, 0.8])
    amt = np.array([100.0, 50.0, 7.0])
    c = hypothetical_cost(y, s, amt, 0.5, CostAssumptions(alert_cost=10.0))
    assert c["alert_cost_total"] == 20.0  # two alerts
    assert c["missed_fraud_amount"] == 50.0
    assert c["reference_flag_nothing"] == 150.0
    assert c["cost_index_vs_flag_nothing"] == pytest.approx(70 / 150)


def test_choose_threshold_policies():
    sweep = pd.DataFrame(
        {
            "threshold": [0.1, 0.5, 0.9],
            "total_cost": [5, 3, 3],
            "f1": [0.2, 0.6, 0.4],
            "precision": [0.1, 0.4, 0.7],
            "recall": [0.9, 0.6, 0.3],
        }
    )
    assert choose_threshold(sweep, "min_cost") == 0.9  # tie -> fewer alerts
    assert choose_threshold(sweep, "max_f1") == 0.5
    assert choose_threshold(sweep, "precision_floor", 0.35) == 0.5
    with pytest.raises(ValueError):
        choose_threshold(sweep, "precision_floor", 0.99)
    with pytest.raises(ValueError):
        choose_threshold(sweep, "nope")


def test_threshold_sweep_is_sorted_and_complete():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    s = rng.random(500)
    sw = threshold_sweep(y, s, np.ones(500))
    assert sw["threshold"].is_monotonic_increasing
    assert {"precision", "recall", "total_cost", "fpr"} <= set(sw.columns)


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    s = y * 0.5 + rng.random(2000)
    lo, hi = bootstrap_ci(y, s, n_boot=50)
    assert lo <= ranking_metrics(y, s)["pr_auc"] <= hi


def test_ece_zero_when_perfectly_calibrated_bins():
    p = np.repeat([0.0, 1.0], 100)
    assert expected_calibration_error(p.astype(int), p, n_bins=2) == pytest.approx(0.0)


def test_calibrators_are_monotone_and_bounded():
    rng = np.random.default_rng(2)
    s = rng.random(3000)
    y = (rng.random(3000) < s**3).astype(int)
    grid = np.linspace(0.01, 0.99, 50)
    for m in ("none", "sigmoid", "isotonic"):
        p = ScoreCalibrator(m).fit(s, y).transform(grid)
        assert np.all(np.diff(p) >= -1e-12) and p.min() >= 0 and p.max() <= 1
    cmp = compare_calibrators(s[:1500], y[:1500], s[1500:], y[1500:])
    assert cmp["isotonic"]["brier"] < cmp["none"]["brier"]
    with pytest.raises(ValueError):
        ScoreCalibrator("magic")


# ---------------------------------------------------------------------------- models


class _StubBuilder:
    """Stands in for a fitted FeatureBuilder (only the attributes the zoo reads)."""

    def __init__(self, cols):
        self.feature_names_ = cols
        self.code_columns_ = ["cat"]
        self.linear_numeric_columns_ = [c for c in cols if c != "cat"]


def _xy(n=1200, seed=3):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n), "cat": rng.integers(0, 3, n).astype(float)}
    ).astype(np.float32)
    X.loc[::17, "b"] = np.nan
    y = (X["a"] + rng.normal(scale=0.5, size=n) > 1.6).astype(int).to_numpy()
    return X, y


def test_model_config_rejects_inapplicable_strategy():
    with pytest.raises(ValueError):
        ModelConfig("xgboost", "smote")
    with pytest.raises(ValueError):
        ModelConfig("isolation_forest", "class_weight")
    assert ModelConfig("logreg", "smote", {"C": 1.0}).label == "logreg__smote__C1.0"


@pytest.mark.parametrize(
    "family,strategy,params",
    [
        ("logreg", "smote", {}),
        ("logreg", "class_weight", {}),
        ("random_forest", "undersample", {"n_estimators": 20}),
        ("xgboost", "undersample", {"n_estimators": 30}),
        ("isolation_forest", "none", {"n_estimators": 20}),
    ],
)
def test_pipelines_score_every_row_and_resample_only_in_fit(family, strategy, params):
    X, y = _xy()
    cfg = ModelConfig(family, strategy, params)
    pipe = build_pipeline(cfg, _StubBuilder(list(X.columns)), y)
    fit_pipeline(pipe, cfg, X.iloc[:900], y[:900], X.iloc[900:], y[900:])
    s = predict_score(pipe, cfg, X.iloc[900:])
    assert s.shape == (300,) and np.isfinite(s).all()
    if cfg.supervised:
        assert ranking_metrics(y[900:], s)["roc_auc"] > 0.7


def test_xgboost_fixed_rounds_without_validation():
    X, y = _xy()
    cfg = ModelConfig("xgboost", "none", {"n_estimators": 12, "early_stopping_rounds": None})
    pipe = build_pipeline(cfg, _StubBuilder(list(X.columns)), y)
    info = fit_pipeline(pipe, cfg, X, y)
    assert pipe.named_steps["clf"].get_booster().num_boosted_rounds() == 12
    assert info["fit_seconds"] >= 0
