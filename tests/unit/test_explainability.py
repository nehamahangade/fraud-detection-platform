"""SHAP explanations: additivity, agreement with the model, families, reason codes.

Uses a small XGBoost model trained on SYNTHETIC TEST FIXTURES; not a project result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier

from fraud_detection.explainability.explain import (
    describe_feature,
    explain_text,
    family_contributions,
    family_of,
    global_family_importance,
    global_importance,
    missingness_share,
    reason_codes,
    tree_shap,
)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame(
        {
            "TransactionAmt": rng.lognormal(4, 1, n),
            "V1": rng.normal(size=n),
            "V2": rng.normal(size=n),
            "hist_card1_n_24h": rng.poisson(1, n).astype(float),
            "card4": rng.integers(0, 3, n).astype(float),
        }
    ).astype(np.float32)
    X.loc[rng.random(n) < 0.3, "V2"] = np.nan
    logit = -3 + 1.5 * X["V1"] + 0.8 * X["hist_card1_n_24h"] + np.where(X["V2"].isna(), 1.0, 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    clf = XGBClassifier(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.1,
        early_stopping_rounds=10,
        eval_metric="aucpr",
        random_state=0,
    )
    pipe = Pipeline([("sampler", RandomUnderSampler(sampling_strategy=0.5, random_state=0)), ("clf", clf)])
    pipe.fit(X.iloc[:2000], y[:2000], clf__eval_set=[(X.iloc[2000:], y[2000:])], clf__verbose=False)
    assert clf.best_iteration < 399  # early stopping happened, so iteration range matters
    return pipe, X.iloc[2000:], y[2000:]


def test_shap_values_add_up_to_the_models_own_output(fitted):
    pipe, X, _ = fitted
    ex = tree_shap(pipe, X)
    assert ex.check_additivity() < 1e-3
    p = 1 / (1 + np.exp(-ex.margin))
    np.testing.assert_allclose(p, pipe.predict_proba(X)[:, 1], atol=1e-5)


def test_shap_rejects_non_tree_models():
    from sklearn.linear_model import LogisticRegression

    pipe = Pipeline([("clf", LogisticRegression().fit([[0], [1]], [0, 1]))])
    with pytest.raises(TypeError):
        tree_shap(pipe, pd.DataFrame({"a": [0.0]}))


def test_strong_signal_ranks_first(fitted):
    pipe, X, _ = fitted
    imp = global_importance(tree_shap(pipe, X).values)
    assert imp["feature"].iloc[0] == "V1"
    assert imp["share"].sum() == pytest.approx(1.0)


def test_family_contributions_preserve_totals(fitted):
    pipe, X, _ = fitted
    v = tree_shap(pipe, X).values
    fam = family_contributions(v)
    np.testing.assert_allclose(fam.sum(axis=1), v.sum(axis=1), rtol=1e-5, atol=1e-5)
    assert family_of("V1") == family_of("V2") == "Vesta features"
    assert set(global_family_importance(v)["family"]) == set(fam.columns)


def test_missingness_attribution_is_visible(fitted):
    pipe, X, _ = fitted
    v = tree_shap(pipe, X).values
    m = missingness_share(v, X).set_index("feature")
    assert m.loc["V2", "missing_rate"] > 0.2
    # the fixture makes a missing V2 risk-increasing
    assert m.loc["V2", "mean_shap_when_missing"] > m.loc["V2", "mean_shap_when_present"]


def test_reason_codes_and_text(fitted):
    pipe, X, _ = fitted
    ex = tree_shap(pipe, X)
    i = int(np.argmax(ex.margin))
    display = pd.Series({"card4": "visa", "TransactionAmt": float(X["TransactionAmt"].iloc[i])})
    codes = reason_codes(ex.values.iloc[i], ex.X.iloc[i], display, top_k=3)
    up = [c for c in codes if c["direction"] == "increases_risk"]
    assert 1 <= len(up) <= 3
    assert all(c["shap_log_odds"] > 0 for c in up)
    assert up == sorted(up, key=lambda c: -c["shap_log_odds"])
    by = {c["feature"]: c for c in codes}
    if "card4" in by:
        assert by["card4"]["value"] == "visa"  # original category, not its integer code
    text = explain_text(codes, 0.42, 0.2)
    assert "at or above" in text and "not proof of fraud" in text
    assert "below" in explain_text(codes, 0.1, 0.2)


def test_missing_values_are_reported_as_missing(fitted):
    pipe, X, _ = fitted
    ex = tree_shap(pipe, X)
    i = int(np.flatnonzero(X["V2"].isna().to_numpy())[0])
    codes = reason_codes(ex.values.iloc[i], ex.X.iloc[i], top_k=10)
    v2 = [c for c in codes if c["feature"] == "V2"]
    assert not v2 or v2[0]["value"] == "missing"


@pytest.mark.parametrize(
    "feature,expected",
    [
        ("hist_card1_n_24h", "Earlier transactions on this card in the previous 24 hours"),
        ("V258", "Vesta engineered feature V258 (meaning not disclosed)"),
        ("miss_block_03", "Missing-data pattern 03"),
        ("freq_P_emaildomain", "How common this purchaser email domain is"),
        ("C13", "masked"),
    ],
)
def test_descriptions_never_invent_meaning_for_masked_fields(feature, expected):
    assert expected in describe_feature(feature)


def test_same_meaning_inputs_merge_into_one_reason():
    values = pd.Series(
        {"TransactionAmt": 0.4, "amt_log1p": 0.3, "rel_hour_sin": -0.2, "rel_hour_cos": -0.1, "V1": 0.05}
    )
    X = pd.Series(
        {
            "TransactionAmt": 120.0,
            "amt_log1p": np.log1p(120.0),
            "rel_hour_sin": 0.5,
            "rel_hour_cos": 0.1,
            "V1": 1.0,
        }
    )
    codes = reason_codes(values, X, pd.Series({"TransactionAmt": 120.0, "rel_hour": 14.0}), top_k=5)
    descs = [c["description"] for c in codes]
    assert len(descs) == len(set(descs))
    amt = next(c for c in codes if c["description"] == "Transaction amount")
    assert amt["shap_log_odds"] == pytest.approx(0.7) and amt["value"] == "120.00"
    hour = next(c for c in codes if c["direction"] == "decreases_risk")
    assert hour["shap_log_odds"] == pytest.approx(-0.3) and hour["value"].startswith("14:00")


def test_extreme_probabilities_are_not_printed_as_certainties():
    assert "> 99.9%" in explain_text([], 0.99996, 0.05)
    assert "< 0.1%" in explain_text([], 0.00002, 0.05)


def test_waterfall_bars_add_up_to_the_score_difference():
    from fraud_detection.explainability.plots import fig_waterfall

    codes = pd.DataFrame({"description": ["a", "b"], "value": ["1", "2"], "shap_log_odds": [0.5, -0.2]})
    fig = fig_waterfall(codes, base=-3.0, margin=-1.0, title="t", subtitle="s")
    widths = [p.get_width() for p in fig.axes[0].patches]
    assert sum(widths) == pytest.approx(2.0)  # margin - base
    assert len(widths) == 3  # two reasons + "all other inputs combined"


def test_narrative_mentions_large_unlisted_remainder():
    assert "not the whole picture" in explain_text([], 0.5, 0.1, rest=2.0)
    assert "not the whole picture" not in explain_text([], 0.5, 0.1, rest=0.1)
