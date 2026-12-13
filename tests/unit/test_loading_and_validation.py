import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.data.loading import (
    DataNotAvailableError,
    load_split,
    merge_transaction_identity,
)
from fraud_detection.data.validation import (
    DataValidationError,
    check_temporal_order,
    missing_by_group,
    missing_value_summary,
    validate_transactions,
)
from fraud_detection.features.leakage import (
    LeakageError,
    assert_no_leakage,
    assert_time_ordered_split,
)

# ---------------------------------------------------------------- loading


def test_load_split_left_joins_and_sorts_by_time(raw_dir):
    df = load_split(raw_dir, "train")
    assert list(df[schema.ID_COL]) == [1, 2, 3, 4]  # sorted by TransactionDT
    assert list(df["has_identity"]) == [1, 0, 1, 0]  # no transaction dropped
    assert df.loc[df.has_identity == 0, "DeviceType"].isna().all()


def test_test_identity_columns_are_normalized_on_load(raw_dir):
    df = load_split(raw_dir, "test")
    assert "id_01" in df.columns and "id-01" not in df.columns
    assert schema.TARGET_COL not in df.columns


def test_missing_file_raises_with_guide_pointer(tmp_path):
    with pytest.raises(DataNotAvailableError, match="docs/dataset.md"):
        load_split(tmp_path, "train")


def test_merge_rejects_duplicate_identity_keys():
    txn = pd.DataFrame({schema.ID_COL: [1, 2]})
    ident = pd.DataFrame({schema.ID_COL: [1, 1], "DeviceType": ["a", "b"]})
    with pytest.raises(ValueError, match="duplicate"):
        merge_transaction_identity(txn, ident)


def test_downcast_preserves_values(raw_dir):
    full = load_split(raw_dir, "train", downcast=False)
    small = load_split(raw_dir, "train", downcast=True)
    np.testing.assert_allclose(full[schema.AMOUNT_COL], small[schema.AMOUNT_COL])
    assert small[schema.AMOUNT_COL].dtype == np.float32


# ------------------------------------------------------------- validation


def test_clean_train_frame_passes(train_txn):
    report = validate_transactions(train_txn, "train", labelled=True)
    assert report.passed, report.issues


@pytest.mark.parametrize(
    "mutate,check",
    [
        (lambda d: d.assign(TransactionID=[1, 1, 2, 3]), "id_unique"),
        (lambda d: d.assign(isFraud=[0, 1, 2, 0]), "target_binary"),
        (lambda d: d.assign(isFraud=[0, 1, np.nan, 0]), "target_binary"),
        (lambda d: d.assign(TransactionDT=[1, -5, 3, 4]), "time_non_negative"),
        (lambda d: d.drop(columns=[schema.TARGET_COL]), "target_present"),
        (lambda d: d.drop(columns=[schema.AMOUNT_COL]), "required_columns"),
    ],
)
def test_validation_catches_errors(train_txn, mutate, check):
    report = validate_transactions(mutate(train_txn), "train", labelled=True)
    assert check in {i.check for i in report.errors}
    with pytest.raises(DataValidationError):
        report.raise_for_errors()


def test_label_in_unlabelled_split_is_an_error(train_txn):
    report = validate_transactions(train_txn, "test", labelled=False)
    assert "target_absent" in {i.check for i in report.errors}


def test_non_positive_amount_is_a_warning_not_an_error(train_txn):
    report = validate_transactions(train_txn.assign(TransactionAmt=[0.0, 1, 2, 3]), "train", True)
    assert report.passed
    assert "amount_positive" in {i.check for i in report.issues}


def test_temporal_order(train_txn, test_txn):
    assert check_temporal_order(train_txn, test_txn).passed
    overlapping = test_txn.assign(TransactionDT=[350, 1100])
    assert "temporal_order" in {i.check for i in check_temporal_order(train_txn, overlapping).errors}


def test_missing_value_summary():
    df = pd.DataFrame({"V1": [np.nan, np.nan, 1, 2], "card1": [1, 2, 3, 4], "id_01": [np.nan] * 4})
    s = missing_value_summary(df)
    assert list(s["column"]) == ["id_01", "V1", "card1"]
    assert list(s["pct_missing"]) == [100.0, 50.0, 0.0]
    g = missing_by_group(df).set_index("feature_group")
    assert g.loc["vesta", "mean_pct_missing"] == 50.0


# ---------------------------------------------------------------- leakage


def test_target_and_id_are_rejected_as_features():
    with pytest.raises(LeakageError, match="isFraud"):
        assert_no_leakage(["TransactionAmt", "isFraud"])
    with pytest.raises(LeakageError, match="TransactionID"):
        assert_no_leakage(["TransactionID", "C1"])
    with pytest.raises(LeakageError, match="card1_isfraud_mean"):
        assert_no_leakage(["card1_isfraud_mean"])
    assert_no_leakage(["TransactionAmt", "C1", "card1"])


def test_eval_window_must_follow_training_window():
    assert_time_ordered_split(train_max_dt=100, eval_min_dt=101, label="valid")
    with pytest.raises(LeakageError):
        assert_time_ordered_split(train_max_dt=100, eval_min_dt=100, label="valid")
