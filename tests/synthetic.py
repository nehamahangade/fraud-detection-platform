"""SYNTHETIC TEST FIXTURES: a small merged-transaction frame and a persisted model built from it.

They exercise code paths (persistence, loading, serving, explanation) end to end. They are not
IEEE-CIS data, their scores mean nothing, and they are never used for reporting or display.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection.data import schema
from fraud_detection.evaluation.calibration import ScoreCalibrator
from fraud_detection.features.engineering import build_feature_frame
from fraud_detection.features.pipeline import FeatureBuilder
from fraud_detection.models.zoo import ModelConfig, build_pipeline, fit_pipeline, predict_score


def merged_frame(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = schema.TRAIN_TRANSACTION_COLS + schema.IDENTITY_ID_COLS + ["DeviceType", "DeviceInfo"]
    df = pd.DataFrame(np.nan, index=range(n), columns=cols)
    df[schema.ID_COL] = np.arange(1, n + 1)
    df[schema.TIME_COL] = np.sort(rng.integers(86_400, 86_400 * 60, n))
    df[schema.AMOUNT_COL] = rng.choice([9.99, 25.0, 100.0, 12.345, 300.0], n)
    df["ProductCD"] = rng.choice(["W", "C", "H"], n)
    df["card1"] = rng.integers(1000, 1020, n)
    df["card4"] = rng.choice(["visa", "mastercard"], n)
    df["addr1"] = np.where(rng.random(n) < 0.8, rng.integers(100, 110, n), np.nan)
    df["D1"] = rng.integers(0, 30, n).astype(float)
    df["P_emaildomain"] = rng.choice(["gmail.com", "yahoo.com", "anonymous.com"], n)
    ident = rng.random(n) < 0.3
    df["DeviceType"] = np.where(ident, rng.choice(["desktop", "mobile"], n), None)
    df["DeviceInfo"] = np.where(ident, rng.choice(["Windows", "iOS Device", "SM-G930V"], n), None)
    for i in range(1, 15):
        df[f"C{i}"] = rng.poisson(2, n).astype(float)
    for i in range(1, 40):
        df[f"V{i}"] = rng.normal(size=n)
    df["M1"] = rng.choice(["T", "F"], n)
    df["has_identity"] = ident.astype(np.int8)
    logit = -3 + 1.2 * df["V1"] + 0.02 * (df[schema.AMOUNT_COL] > 200) * 50 + (df["ProductCD"] == "C")
    df[schema.TARGET_COL] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def make_model_dir(
    models_dir: Path, version: str = "fraudlens-xgboost-20260101-000000"
) -> tuple[Path, pd.DataFrame]:
    """Train a tiny model on the synthetic frame and persist it like models.experiment does."""
    raw = merged_frame()
    feats = build_feature_frame(raw)
    tr, va = feats.iloc[:1100], feats.iloc[1100:]
    builder = FeatureBuilder(min_category_count=5, corr_sample_rows=5_000).fit(tr)
    cfg = ModelConfig("xgboost", "none", {"n_estimators": 60, "max_depth": 3})
    ytr = tr[schema.TARGET_COL].to_numpy()
    yva = va[schema.TARGET_COL].to_numpy()
    pipe = build_pipeline(cfg, builder, ytr)
    fit_pipeline(pipe, cfg, builder.transform(tr), ytr, builder.transform(va), yva)
    cal = ScoreCalibrator("sigmoid").fit(predict_score(pipe, cfg, builder.transform(va)), yva)
    d = models_dir / version
    d.mkdir(parents=True)
    joblib.dump(builder, d / "feature_builder.joblib")
    joblib.dump(pipe, d / "model_pipeline.joblib")
    joblib.dump(cal, d / "calibrator.joblib")
    (d / "threshold.json").write_text(
        json.dumps({"threshold": 0.2, "cost_assumptions": {"status": "HYPOTHETICAL"}})
    )
    (d / "feature_definitions.json").write_text(json.dumps([{"feature": f} for f in builder.feature_names_]))
    meta = {
        "model_version": version,
        "model": {"family": "xgboost", "strategy": "none", "params": cfg.params, "best_iteration": None},
        "data": {"windows": {"train": {"rows": len(tr)}}},
        "calibration": "sigmoid",
        "holdout": {"pr_auc": 0.0, "note": "synthetic fixture"},
        "selection": {"holdout_scored_before_lock": False},
        "intended_use": "test fixture",
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    (d / "experiment_results.csv").write_text("label\nfixture\n")
    sample = feats.iloc[1100:1150]
    sample.to_parquet(d / "reproducibility_sample_inputs.parquet")
    probs = cal.transform(predict_score(pipe, cfg, builder.transform(sample)))
    pd.DataFrame(
        {schema.ID_COL: sample[schema.ID_COL].to_numpy(), "calibrated_probability": probs}
    ).to_parquet(d / "reproducibility_sample_scores.parquet")
    return d, raw


def request_from_raw(row: pd.Series) -> dict:
    """Turn a merged-frame row into an API payload (None for missing)."""
    from fraud_detection.serving.schemas import payload_from_raw

    return payload_from_raw(row.to_dict())
