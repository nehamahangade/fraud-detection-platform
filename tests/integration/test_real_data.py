"""Checks against the real IEEE-CIS files. Skipped, with the reason shown, when they are absent."""

import pytest

from fraud_detection.config import get_settings
from fraud_detection.data.acquisition import check_raw_data
from fraud_detection.data.loading import load_split
from fraud_detection.data.validation import validate_transactions

RAW = get_settings().raw_dir
pytestmark = [
    pytest.mark.requires_data,
    pytest.mark.skipif(
        not check_raw_data(RAW).ready_for_training,
        reason=f"IEEE-CIS training files not in {RAW} (see docs/dataset.md)",
    ),
]


def test_real_headers_match_contract():
    status = check_raw_data(RAW)
    bad = {f.filename: f.missing_columns for f in status.files if f.present and not f.header_ok}
    assert not bad


def test_real_train_sample_validates():
    df = load_split(RAW, "train", nrows=50_000)
    report = validate_transactions(df, "train_sample", labelled=True)
    assert report.passed, [i.message for i in report.errors]
