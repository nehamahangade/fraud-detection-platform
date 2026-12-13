"""Display labels for model inputs: examples, honesty for masked fields, and full coverage.

The coverage tests build features from SYNTHETIC TEST FIXTURES; the persisted-model test runs only
where the trained model is present.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.explainability.explain import explain_text, reason_codes
from fraud_detection.explainability.labels import (
    anonymized_note,
    feature_label,
    is_anonymized,
    label_map,
    reason_label,
    reason_technical,
    with_technical,
)
from fraud_detection.features.engineering import build_feature_frame
from fraud_detection.features.pipeline import FeatureBuilder
from tests.synthetic import merged_frame


@pytest.mark.parametrize(
    ("feature", "label"),
    [
        ("TransactionAmt", "Transaction Amount"),
        ("freq_card1", "Card 1 Transaction Frequency"),
        ("freq_addr1", "Address Transaction Frequency"),
        ("hist_card_email_amt_ratio_prior_mean", "Historical Card–Email Amount Ratio"),
        ("C13", "Anonymized Transaction Signal 13"),
        ("C1", "Anonymized Transaction Signal 1"),
        ("D5", "Anonymized Time-Delta Signal 5"),
        ("V258", "Anonymized Vesta Signal 258"),
        ("M4", "Anonymized Match Signal 4"),
        ("id_01", "Anonymized Identity Signal 1"),
        ("card1", "Card 1 (Anonymized)"),
        ("hist_card1_n_24h", "Historical Card Transactions (Previous 24 Hours)"),
        ("hist_uid_secs_since_prev", "Time Since Previous Approximate Customer Profile Transaction"),
        ("miss_block_07", "Missing-Data Pattern 07"),
    ],
)
def test_examples(feature, label):
    assert feature_label(feature) == label


_MASKED_LABEL = re.compile(
    r"Anonymized (Transaction|Time-Delta|Match|Vesta|Identity) Signal \d+|Anonymized Distance \d"
)


@pytest.mark.parametrize(
    "feature",
    schema.C_COLS
    + schema.D_COLS
    + schema.M_COLS
    + schema.V_COLS
    + schema.DIST_COLS
    + schema.IDENTITY_ID_COLS,
)
def test_masked_fields_are_labelled_as_anonymized(feature):
    """Masked columns say so and carry their number; no individual meaning is assigned."""
    assert is_anonymized(feature)
    label = feature_label(feature)
    assert "Anonymized" in label
    assert str(int(re.search(r"\d+", feature)[0])) in label
    if feature not in ("id_30", "id_31", "id_33"):  # readable OS / browser / screen strings
        assert _MASKED_LABEL.fullmatch(label), label
    note = anonymized_note(feature)
    assert note
    if feature not in ("id_30", "id_31", "id_33"):
        assert "not disclosed" in note


def test_documented_fields_are_not_marked_anonymized():
    for f in ("TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain", "hist_card1_n_1h"):
        assert not is_anonymized(f)
        assert anonymized_note(f) is None
    assert is_anonymized("freq_card1")  # frequency of a masked card field


def _all_contract_columns() -> list[str]:
    drop = {schema.ID_COL, schema.TARGET_COL}
    return [c for c in schema.TRAIN_TRANSACTION_COLS + schema.IDENTITY_COLS if c not in drop]


def test_every_raw_column_has_a_label():
    missing = [c for c in _all_contract_columns() if feature_label(c) == c]
    assert not missing


@pytest.fixture(scope="module")
def engineered() -> list[str]:
    feats = build_feature_frame(merged_frame())
    tr = feats.iloc[:1200]
    b = FeatureBuilder(min_category_count=5, corr_sample_rows=5_000).fit(tr)
    drop = {schema.ID_COL, schema.TARGET_COL, schema.TIME_COL}
    return sorted({c for c in feats.columns if c not in drop} | set(b.feature_names_))


def test_every_engineered_feature_has_a_unique_label(engineered):
    assert not [f for f in engineered if feature_label(f) == f]
    dupes = [k for k, v in Counter(feature_label(f) for f in engineered).items() if v > 1]
    assert not dupes


def test_persisted_model_features_are_all_covered():
    from fraud_detection.models.registry import ModelNotAvailableError, load_bundle

    try:
        names = load_bundle().feature_names
    except (ModelNotAvailableError, FileNotFoundError, OSError):
        pytest.skip("trained model not present")
    labels = label_map(names)
    assert not [f for f, lbl in labels.items() if lbl == f]
    assert len(set(labels.values())) == len(names)


def test_reason_labels_merge_like_reason_codes():
    assert reason_label("amt_log1p") == reason_label("TransactionAmt") == "Transaction Amount"
    assert reason_label("rel_hour_sin") == reason_label("rel_hour_cos") == "Hour of Day"
    assert reason_technical("amt_log1p") == "TransactionAmt + amt_log1p"
    assert reason_technical("C13") == "C13"
    assert with_technical("C13") == "Anonymized Transaction Signal 13 (C13)"
    assert with_technical("not_a_feature") == "not_a_feature"


def test_labels_are_presentation_only():
    """Reason codes keep the original column names; labels are applied to a copy for display."""
    values = pd.Series({"C13": 1.2, "amt_log1p": 0.4, "V258": -0.6})
    X = pd.Series({"C13": 0.0, "amt_log1p": np.log1p(120.0), "V258": 1.0})
    codes = reason_codes(values, X, pd.Series({"TransactionAmt": 120.0}), top_k=5)
    assert {c["feature"] for c in codes} == {"C13", "amt_log1p", "V258"}
    shown = [{**c, "description": reason_label(c["feature"])} for c in codes]
    text = explain_text(shown, 0.9, 0.05)
    assert "Anonymized Transaction Signal 13" in text and "Transaction Amount" in text
    assert codes[0]["description"] != shown[0]["description"]  # the original list is untouched


def test_frequency_notes_describe_the_frequency_not_the_field():
    note = anonymized_note("freq_card1")
    assert note.startswith("Share of training transactions with the same card1 value")
    assert anonymized_note("freq_P_emaildomain") is None  # documented field: no anonymized note
