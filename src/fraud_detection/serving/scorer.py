"""Online scoring with exactly the offline transformations.

request -> contract row (training dtypes) + earlier rows of the same card from the store
        -> build_feature_frame -> fitted FeatureBuilder -> model -> calibrator -> threshold / band
        -> TreeSHAP reason codes

Nothing here is re-fitted. If the store holds the same history the offline evaluation saw,
the online probability equals the offline probability (tested in
tests/integration/test_serving_consistency.py).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_detection.data import schema
from fraud_detection.explainability.explain import reason_codes, tree_shap
from fraud_detection.features.engineering import history_features, row_features
from fraud_detection.models.registry import ModelBundle
from fraud_detection.serving.store import TransactionStore

#: Bands on the calibrated probability. Below the validation-chosen threshold is always "low";
#: above it, bands split at probability 0.5 (more likely fraud than not) and 0.8.
BAND_EDGES = {"high": 0.5, "critical": 0.8}


def risk_band(p: float, threshold: float) -> str:
    if p < threshold:
        return "low"
    if p >= BAND_EDGES["critical"]:
        return "critical"
    if p >= BAND_EDGES["high"]:
        return "high"
    return "elevated"


def band_definitions(threshold: float) -> dict[str, str]:
    return {
        "low": f"p < {threshold:.4f} (below the review threshold)",
        "elevated": f"{threshold:.4f} ≤ p < 0.5",
        "high": "max(threshold, 0.5) ≤ p < 0.8",
        "critical": "p ≥ max(threshold, 0.8)",
    }


#: The only inputs history features read (keys: card1, addr1, P_emaildomain, D1 -> account-start day).
HISTORY_INPUTS = [schema.ID_COL, schema.TIME_COL, schema.AMOUNT_COL, "card1", "addr1", "P_emaildomain", "D1"]


def raw_columns() -> list[str]:
    return [
        *schema.TEST_TRANSACTION_COLS,
        *schema.IDENTITY_ID_COLS,
        "DeviceType",
        "DeviceInfo",
        "has_identity",
    ]


def training_dtypes(bundle: ModelBundle) -> dict[str, object]:
    """Raw-column dtypes of the training frame, read from the sample persisted with the model."""
    sample = pd.read_parquet(bundle.path / "reproducibility_sample_inputs.parquet")
    return {c: sample[c].dtype for c in raw_columns() if c in sample.columns}


class InputTypeError(ValueError):
    """A request value does not fit the type the model was trained on (mapped to HTTP 422)."""


def conform(frame: pd.DataFrame, dtypes: dict[str, object], columns: list[str] | None = None) -> pd.DataFrame:
    """Cast to training dtypes so encodings see identical values (e.g. card1 '9500', not '9500.0')."""
    cols = columns or raw_columns()
    out = frame.reindex(columns=cols)
    for c, dt in ((c, dtypes[c]) for c in cols if c in dtypes):
        s = out[c]
        try:
            if pd.api.types.is_integer_dtype(dt):
                num = pd.to_numeric(s, errors="raise")
                out[c] = num.astype("Int64") if num.isna().any() else num.astype(dt)
            elif pd.api.types.is_float_dtype(dt) or pd.api.types.is_bool_dtype(dt):
                num = pd.to_numeric(s, errors="raise")
                out[c] = num.astype("float64" if num.isna().any() else dt)
            else:
                out[c] = s.astype(object).where(s.notna(), np.nan)
        except (ValueError, TypeError) as e:
            raise InputTypeError(f"{c} must be numeric for this model") from e
    return out


def history_rows(target: pd.DataFrame, past: pd.DataFrame | None) -> pd.DataFrame:
    """History features for each ``target`` row, given earlier transactions ``past``.

    Equivalent to ``build_feature_frame`` on (past + target), restricted to the target rows:
    history features read only ``HISTORY_INPUTS``, so only those columns of the past are needed.
    Shared by the online scorer (one row) and the batch scorer (a whole window), so both compute
    the same values. Both frames must already be in training dtypes (:func:`conform`).
    """
    small = target[HISTORY_INPUTS]
    if past is not None and len(past):
        with warnings.catch_warnings():
            # an all-missing column (e.g. no email domain) triggers a pandas dtype-inference
            # FutureWarning; values are unaffected and equality with offline features is tested
            warnings.simplefilter("ignore", FutureWarning)
            small = pd.concat([past[HISTORY_INPUTS], small], ignore_index=True)
        small = small.drop_duplicates(subset=schema.ID_COL, keep="last")  # the target row wins
    small = small.sort_values([schema.TIME_COL, schema.ID_COL], kind="mergesort").reset_index(drop=True)
    feats = history_features(small)
    feats.index = small[schema.ID_COL].to_numpy()
    return feats.loc[target[schema.ID_COL].to_numpy()].set_axis(target.index)


def feature_rows(target: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Raw columns + row-level features + history features (the build_feature_frame layout)."""
    return pd.concat([target, row_features(target), hist], axis=1)


@dataclass
class Scored:
    transaction_id: int
    probability: float
    band: str
    flagged: bool
    reasons: list[dict]
    history_rows: int
    other_inputs_log_odds: float
    base_log_odds: float  # the model's average output (TreeSHAP expected value)
    model_log_odds: float  # base + every SHAP value = the model's raw output before calibration


class Scorer:
    def __init__(self, bundle: ModelBundle, store: TransactionStore, top_k: int = 5):
        if bundle.config.family != "xgboost":
            raise TypeError("online reason codes require the XGBoost family")
        self.bundle = bundle
        self.store = store
        self.top_k = top_k
        self.dtypes = training_dtypes(bundle)

    def features_for(self, row: dict) -> tuple[pd.DataFrame, pd.DataFrame, int]:
        """(feature-frame row, model-input row, number of history rows used)."""
        tid = int(row[schema.ID_COL])
        hist = self.store.history_for(row.get("card1"), int(row[schema.TIME_COL]), exclude_id=tid)
        target = conform(pd.DataFrame([row]), self.dtypes)
        past = conform(hist, self.dtypes, columns=HISTORY_INPUTS) if len(hist) else None
        frame = feature_rows(target, history_rows(target, past))
        return frame, self.bundle.transform(frame), len(hist)

    def score(self, row: dict) -> Scored:
        fr, X, n_hist = self.features_for(row)
        prob = float(self.bundle.probability(X)[0])
        ex = tree_shap(self.bundle.pipeline, X)
        codes = reason_codes(ex.values.iloc[0], ex.X.iloc[0], fr.iloc[0], top_k=self.top_k)
        thr = self.bundle.threshold
        rest = float(ex.margin[0] - ex.base[0] - sum(c["shap_log_odds"] for c in codes))
        return Scored(
            int(row[schema.ID_COL]),
            prob,
            risk_band(prob, thr),
            prob >= thr,
            codes,
            n_hist,
            rest,
            float(ex.base[0]),
            float(ex.margin[0]),
        )
