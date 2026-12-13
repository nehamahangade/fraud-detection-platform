"""A persisted model must reproduce the scores it stored at training time.

Skipped, with the reason shown, until `python -m fraud_detection.models.experiment` has saved a model.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import get_settings
from fraud_detection.features.pipeline import FORBIDDEN
from fraud_detection.models.zoo import ModelConfig, predict_score

MODELS = get_settings().models_dir
VERSIONS = (
    sorted(p for p in MODELS.glob("fraudlens-*") if (p / "metadata.json").is_file())
    if MODELS.is_dir()
    else []
)
pytestmark = [
    pytest.mark.requires_data,
    pytest.mark.skipif(not VERSIONS, reason=f"no trained model in {MODELS} (run the Phase 3 experiment)"),
]


@pytest.fixture(scope="module")
def bundle():
    d = VERSIONS[-1]
    meta = json.loads((d / "metadata.json").read_text())
    return d, meta


def test_persisted_artifacts_are_complete(bundle):
    d, meta = bundle
    for f in (
        "feature_builder.joblib",
        "model_pipeline.joblib",
        "calibrator.joblib",
        "threshold.json",
        "feature_definitions.json",
        "metadata.json",
        "experiment_results.csv",
    ):
        assert (d / f).is_file(), f
    thr = json.loads((d / "threshold.json").read_text())
    assert 0 < thr["threshold"] < 1 and thr["cost_assumptions"]["status"] == "HYPOTHETICAL"
    assert meta["selection"]["holdout_scored_before_lock"] is False


def test_persisted_model_reproduces_stored_scores(bundle):
    d, meta = bundle
    builder = joblib.load(d / "feature_builder.joblib")
    pipe = joblib.load(d / "model_pipeline.joblib")
    cal = joblib.load(d / "calibrator.joblib")
    cfg = ModelConfig(meta["model"]["family"], meta["model"]["strategy"], meta["model"]["params"])
    X = pd.read_parquet(d / "reproducibility_sample_inputs.parquet")
    expected = pd.read_parquet(d / "reproducibility_sample_scores.parquet")
    Xt = builder.transform(X)
    assert not set(Xt.columns) & FORBIDDEN
    got = cal.transform(predict_score(pipe, cfg, Xt))
    np.testing.assert_allclose(got, expected["calibrated_probability"].to_numpy(), rtol=1e-6, atol=1e-7)
