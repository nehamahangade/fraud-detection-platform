"""Unit tests for the analysis package, on small hand-built frames with known answers."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.analysis import eda, leakage_audit, quality
from fraud_detection.analysis.stats import (
    population_stability_index,
    rate_table,
    univariate_auc,
    wilson_interval,
)

# ------------------------------------------------------------------------- stats


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(np.array([0, 5, 10]), np.array([10, 10, 10]))
    assert lo[0] == pytest.approx(0.0, abs=1e-12) and hi[0] == pytest.approx(0.2775, abs=1e-3)
    assert lo[1] == pytest.approx(0.2366, abs=1e-3) and hi[1] == pytest.approx(0.7634, abs=1e-3)
    assert hi[2] == pytest.approx(1.0) and lo[2] == pytest.approx(0.7225, abs=1e-3)


def test_wilson_interval_zero_n_is_nan():
    lo, hi = wilson_interval(np.array([0]), np.array([0]))
    assert np.isnan(lo[0]) and np.isnan(hi[0])


def test_rate_table_counts_rates_and_missing_level():
    df = pd.DataFrame({"g": ["a", "a", "b", None], "isFraud": [1, 0, 1, 1]})
    t = rate_table(df, "g").set_index("g")
    assert t.loc["a", "n"] == 2 and t.loc["a", "rate"] == 0.5
    assert t.loc["<missing>", "positives"] == 1
    assert t["share_of_rows"].sum() == pytest.approx(1.0)
    assert (t["ci_low"] <= t["rate"]).all() and (t["rate"] <= t["ci_high"]).all()


def test_rate_table_folds_rare_levels_into_other():
    df = pd.DataFrame({"g": ["a"] * 5 + ["b"] * 3 + ["c"], "isFraud": [0] * 8 + [1]})
    t = rate_table(df, "g", min_count=3).set_index("g")
    assert list(t.index) == ["a", "b", "<other>"]
    assert t.loc["<other>", "n"] == 1 and t.loc["<other>", "positives"] == 1


def test_univariate_auc_perfect_inverse_and_missing_indicator():
    y = pd.Series([0, 0, 1, 1])
    r = univariate_auc(pd.Series([4.0, 3.0, 2.0, 1.0]), y)
    assert r["auc"] == pytest.approx(0.0) and r["auc_abs"] == pytest.approx(1.0)
    r2 = univariate_auc(pd.Series([np.nan, np.nan, 1.0, 1.0]), y)
    assert r2["missing_indicator_auc_abs"] == pytest.approx(1.0)


def test_psi_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    assert population_stability_index(a, a.copy()) == pytest.approx(0.0, abs=1e-9)
    assert population_stability_index(a, a + 1.0) > 0.25
    cats = pd.Series(["x"] * 50 + ["y"] * 50)
    assert population_stability_index(cats, pd.Series(["x"] * 90 + ["y"] * 10)) > 0.25


# ----------------------------------------------------------------------- quality


def test_find_duplicate_rows_ignores_id_and_compares_labels():
    df = pd.DataFrame({"TransactionID": [1, 2, 3, 4], "a": [1, 1, 2, 1], "isFraud": [0, 1, 0, 0]})
    dups = quality.find_duplicate_rows(df, target="isFraud")
    assert set(dups["TransactionID"]) == {1, 2, 4}
    s = quality.summarize_duplicate_groups(dups)
    assert len(s) == 1 and not s.loc[0, "labels_agree"] and s.loc[0, "n_rows"] == 3


def test_find_duplicate_rows_none():
    df = pd.DataFrame({"TransactionID": [1, 2], "a": [1, 2]})
    assert quality.find_duplicate_rows(df).empty


def test_missing_pattern_groups_recovers_blocks():
    df = pd.DataFrame({"V1": [np.nan, 1, 1], "V2": [np.nan, 2, 2], "V3": [1, np.nan, 3]})
    g = quality.missing_pattern_groups(df, ["V1", "V2", "V3"])
    assert len(g) == 2
    assert g.loc[0, "columns"] == ["V1", "V2"]


def test_redundant_pairs():
    x = np.arange(2000, dtype=float)
    df = pd.DataFrame({"a": x, "b": 2 * x + 1, "c": np.sin(x)})
    p = quality.redundant_pairs(df, ["a", "b", "c"], threshold=0.95)
    assert list(zip(p["a"], p["b"], strict=True)) == [("a", "b")]


def test_profile_columns_flags_constant():
    df = pd.DataFrame({"card1": [1, 1, 1], "C1": [1.0, -2.0, np.nan]})
    p = quality.profile_columns(df).set_index("column")
    assert p.loc["card1", "is_constant"]
    assert p.loc["C1", "n_negative"] == 1
    assert p.loc["C1", "pct_missing"] == pytest.approx(100 / 3)


# --------------------------------------------------------------------------- eda


def _frame(dts, labels=None):
    df = pd.DataFrame(
        {"TransactionID": range(len(dts)), "TransactionDT": dts, "TransactionAmt": [10.0] * len(dts)}
    )
    if labels is not None:
        df["isFraud"] = labels
    return df


def test_add_time_columns():
    d = eda.add_time_columns(_frame([86_400, 86_400 * 8 + 3600 * 5]))
    assert list(d["day"]) == [1, 8] and list(d["week"]) == [0, 1]
    assert list(d["rel_hour"]) == [0, 5] and list(d["rel_weekday"]) == [1, 1]


def test_temporal_windows_are_ordered_and_tie_safe():
    df = _frame([1, 2, 3, 4, 5, 6, 7, 7, 9, 10])
    w = eda.temporal_windows(df, (0.7, 0.15, 0.15))
    assert list(w) == ["train"] * 8 + ["validation", "holdout"]  # tie at DT=7 stays in train
    with pytest.raises(ValueError, match="sorted"):
        eda.temporal_windows(_frame([2, 1]), (0.5, 0.25, 0.25))


def test_fraud_rate_functions_refuse_unlabelled_data():
    with pytest.raises(ValueError, match="labels"):
        eda.amount_by_class(_frame([1, 2]))


def test_amount_precision_classes():
    df = _frame([1, 2, 3], [0, 1, 0]).assign(TransactionAmt=[10.0, 10.5, 10.125])
    t = eda.amount_precision(df).set_index("amount_precision")
    assert set(t.index) == {"whole_amount", "two_decimals", "more_than_two_decimals"}


def test_identity_stratified_standardisation():
    # Within each product the identity gap is zero; the crude gap comes only from product mix.
    df = pd.DataFrame(
        {
            "ProductCD": ["W"] * 100 + ["C"] * 100,
            "has_identity": [0] * 90 + [1] * 10 + [0] * 10 + [1] * 90,
            "isFraud": ([1] * 9 + [0] * 81 + [1] + [0] * 9) + ([1] * 5 + [0] * 5 + [1] * 45 + [0] * 45),
        }
    )
    r = eda.identity_fraud_stratified(df)
    crude = r["crude"].set_index("has_identity")["rate"]
    assert crude[1] > crude[0]
    std = r["standardised"]
    assert std["no_identity_rate_standardised_to_identity_mix"] == pytest.approx(
        std["with_identity_rate_in_shared_strata"]
    )


# ---------------------------------------------------------------------- leakage


def test_time_separation():
    tr, te = _frame([1, 2, 3]), _frame([86_400 * 2, 86_400 * 3]).assign(TransactionID=[10, 11])
    s = leakage_audit.time_separation(tr, te)
    assert not s["overlap"] and s["gap_seconds"] == 86_400 * 2 - 3
    assert not s["train_ids_overlap_test_ids"]


def test_entity_overlap_and_random_vs_temporal():
    # Entity "e" is fraud in early and late rows; "f" appears only late.
    df = pd.DataFrame({"TransactionDT": range(8), "isFraud": [1, 0, 0, 0, 0, 0, 1, 1]})
    key = pd.Series(["e", "x", "x", "x", "x", "x", "e", "f"])
    is_eval = pd.Series([False] * 6 + [True] * 2)
    o = leakage_audit.entity_overlap(df, key, is_eval)
    assert o["eval_fraud_rows"] == 2
    assert o["pct_eval_fraud_entity_had_train_fraud"] == pytest.approx(50.0)


def test_proxy_entity_key_combines_card_addr_and_anchor_day():
    df = pd.DataFrame(
        {
            "TransactionDT": [86_400 * 10, 86_400 * 12],
            "card1": [5, 5],
            "addr1": [100.0, 100.0],
            "D1": [0.0, 2.0],
        }
    )
    k = leakage_audit.proxy_entity_key(df)
    assert k.iloc[0] == k.iloc[1] == "5|100|10"


def test_proxy_entity_key_is_na_when_a_component_is_missing():
    df = pd.DataFrame(
        {
            "TransactionDT": [86_400] * 3,
            "card1": [5, 5, 5],
            "addr1": [np.nan, np.nan, 100.0],
            "D1": [0.0, 0.0, np.nan],
        }
    )
    k = leakage_audit.proxy_entity_key(df)
    assert k.isna().all()  # never pooled into a shared "<NA>" entity


def test_wilson_bounds_stay_in_unit_interval():
    lo, hi = wilson_interval(np.array([0, 15]), np.array([15, 15]))
    assert lo.min() >= 0.0 and hi.max() <= 1.0
