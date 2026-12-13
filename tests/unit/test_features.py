"""Feature engineering: strictly-past history, no pooling of incomplete keys, train-only fitting.

All frames here are small SYNTHETIC TEST FIXTURES that exercise code paths. They are not
IEEE-CIS data and are never used for modelling or display.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.features.definitions import match_spec
from fraud_detection.features.engineering import (
    build_feature_frame,
    email_provider,
    email_suffix,
    entity_key,
    history_features,
    row_features,
)
from fraud_detection.features.pipeline import FORBIDDEN, RARE_CODE, FeatureBuilder

H = 3_600


def _hist(card1, t, amt):
    df = pd.DataFrame({"card1": card1, schema.TIME_COL: t, schema.AMOUNT_COL: amt})
    return history_features(df, keys={"card1": ["card1"]}, windows={"1h": H, "24h": 24 * H})


# ------------------------------------------------------------------------------ keys


def test_entity_key_is_na_when_any_component_missing():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", None]})
    k = entity_key(df, ["a", "b"])
    assert k.iloc[0] == "1|x"
    assert pd.isna(k.iloc[1]) and pd.isna(k.iloc[2])


# --------------------------------------------------------------------------- history


def test_history_uses_only_strictly_earlier_rows():
    h = _hist([1, 1, 1, 1], [0, 100, 100, 5000], [10.0, 20.0, 30.0, 40.0])
    # row 0: no history; rows 1 and 2 share a second -> neither sees the other
    assert h["hist_card1_n_1h"].tolist() == [0, 1, 1, 0]
    assert h["hist_card1_n_24h"].tolist() == [0, 1, 1, 3]
    assert np.isnan(h["hist_card1_secs_since_prev"].iloc[0])
    assert h["hist_card1_secs_since_prev"].iloc[3] == 4900


def test_history_amount_ratio_uses_prior_mean():
    h = _hist([7, 7, 7], [0, 10, 20], [10.0, 30.0, 40.0])
    ratio = h["hist_card1_amt_ratio_prior_mean"].to_numpy()
    assert np.isnan(ratio[0])
    assert ratio[1] == pytest.approx(3.0)
    assert ratio[2] == pytest.approx(40.0 / 20.0)


def test_history_never_pools_missing_keys():
    h = _hist([np.nan, np.nan, np.nan], [0, 10, 20], [1.0, 1.0, 1.0])
    assert h.isna().all().all()


def test_history_is_separate_per_key_and_ignores_input_order():
    t = [0, 10, 20, 30]
    a = _hist([1, 2, 1, 2], t, [1.0, 1.0, 1.0, 1.0])
    assert a["hist_card1_n_1h"].tolist() == [0, 0, 1, 1]
    shuffled = _hist([2, 1, 2, 1], [30, 20, 10, 0], [1.0, 1.0, 1.0, 1.0])
    assert shuffled["hist_card1_n_1h"].tolist() == [1, 1, 0, 0]


def test_history_does_not_read_future_rows():
    base = _hist([1, 1], [0, 10], [1.0, 2.0])
    more = _hist([1, 1, 1], [0, 10, 20], [1.0, 2.0, 999.0])
    pd.testing.assert_frame_equal(base, more.iloc[:2])


# --------------------------------------------------------------------------- row level


def test_email_parsing():
    s = pd.Series(["gmail.com", "hotmail.es", "weird.org", None])
    assert email_provider(s).tolist()[:3] == ["google", "microsoft", "other"]
    assert pd.isna(email_provider(s).iloc[3])
    assert email_suffix(s).tolist()[:3] == ["com", "es", "org"]


def _frame(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = schema.TRAIN_TRANSACTION_COLS + schema.IDENTITY_ID_COLS + ["DeviceType", "DeviceInfo"]
    df = pd.DataFrame(np.nan, index=range(n), columns=cols)
    df[schema.ID_COL] = np.arange(n)
    df[schema.TIME_COL] = np.sort(rng.integers(86_400, 86_400 * 60, n))
    df[schema.TARGET_COL] = (rng.random(n) < 0.1).astype(int)
    df[schema.AMOUNT_COL] = rng.choice([9.99, 25.0, 100.0, 12.345], n)
    df["ProductCD"] = rng.choice(["W", "C", "H"], n)
    df["card1"] = rng.integers(1000, 1020, n).astype(float)
    df["card4"] = rng.choice(["visa", "mastercard"], n)
    df["addr1"] = np.where(rng.random(n) < 0.8, rng.integers(100, 110, n), np.nan)
    df["D1"] = rng.integers(0, 30, n).astype(float)
    df["P_emaildomain"] = rng.choice(["gmail.com", "yahoo.com", "anonymous.com"], n)
    df["DeviceInfo"] = rng.choice(["Windows", "iOS Device", "SM-G930V"], n)
    df["id_31"] = rng.choice(["chrome 63.0", "mobile safari 11.0"], n)
    for i in range(1, 15):
        df[f"C{i}"] = rng.poisson(2, n).astype(float)
    for i in range(1, 40):
        df[f"V{i}"] = rng.normal(size=n)
    df["V2"] = df["V1"] * 2  # perfectly redundant -> one of the pair must be dropped
    df["M1"] = rng.choice(["T", "F"], n)
    df["has_identity"] = df["DeviceInfo"].notna().astype(int)
    return df


def test_row_features_amount_parts():
    rf = row_features(_frame(50))
    assert set(rf["amt_decimals"].unique()) <= {0, 2, 3}
    assert (rf["amt_log1p"] >= 0).all()


@pytest.fixture(scope="module")
def built():
    feats = build_feature_frame(_frame())
    tr, te = feats.iloc[:1200], feats.iloc[1200:].copy()  # corr needs >= 1000 rows
    b = FeatureBuilder(min_category_count=5, corr_sample_rows=5_000).fit(tr)
    return b, tr, te


def test_builder_outputs_no_forbidden_columns(built):
    b, _, te = built
    out = b.transform(te)
    assert not set(out.columns) & FORBIDDEN
    assert not any("isfraud" in c.lower() for c in out.columns)
    assert out.dtypes.eq(np.float32).all()


def test_builder_drops_redundant_v_column(built):
    b, _, _ = built
    assert ("V1" in b.feature_names_) != ("V2" in b.feature_names_)


def test_builder_unseen_category_maps_to_rare_code_and_zero_frequency(built):
    b, _, te = built
    te = te.copy()
    te["card4"] = "brand_never_seen"
    te["card1"] = 999_999.0
    out = b.transform(te)
    assert (out["card4"] == RARE_CODE).all()
    assert (out["freq_card1"] == 0).all()


def test_builder_is_fitted_on_training_rows_only(built):
    b, tr, te = built
    refit = FeatureBuilder(min_category_count=5, corr_sample_rows=5_000).fit(tr)
    # transforming different evaluation data must not change what was learned
    b.transform(te)
    assert refit.feature_names_ == b.feature_names_
    assert refit.freq_maps_ == b.freq_maps_
    assert b.n_fit_rows_ == len(tr)


def test_every_feature_has_exactly_one_documented_spec(built):
    b, _, _ = built
    missing = [c for c in b.feature_names_ if len(match_spec(c)) != 1]
    assert not missing, missing
