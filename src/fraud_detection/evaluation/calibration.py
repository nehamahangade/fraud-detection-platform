"""Post-hoc probability calibration fitted on validation scores (never on training or holdout)."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from fraud_detection.evaluation.metrics import probability_metrics

METHODS = ("none", "sigmoid", "isotonic")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class ScoreCalibrator:
    """Maps raw model scores to calibrated probabilities.

    * ``none``: identity (scores clipped to [0, 1]).
    * ``sigmoid``: Platt scaling, logistic regression on logit(score).
    * ``isotonic``: monotone step function (needs enough positives; ties preserved).
    """

    def __init__(self, method: str = "isotonic"):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method

    def fit(self, score: np.ndarray, y: np.ndarray) -> ScoreCalibrator:
        y = np.asarray(y).astype(int)
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(score).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(score, y)
        return self

    def transform(self, score: np.ndarray) -> np.ndarray:
        score = np.asarray(score, dtype=float)
        if self.method == "none":
            return np.clip(score, 0.0, 1.0)
        if self.method == "sigmoid":
            return self.model_.predict_proba(_logit(score).reshape(-1, 1))[:, 1]
        return self.model_.predict(score)


def compare_calibrators(
    score_fit: np.ndarray, y_fit: np.ndarray, score_eval: np.ndarray, y_eval: np.ndarray
) -> dict[str, dict[str, float]]:
    """Fit each method on the earlier part of validation, evaluate on the later part."""
    out = {}
    for m in METHODS:
        cal = ScoreCalibrator(m).fit(score_fit, y_fit)
        out[m] = probability_metrics(y_eval, cal.transform(score_eval))
    return out
