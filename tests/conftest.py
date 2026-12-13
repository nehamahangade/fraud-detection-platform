"""Shared fixtures.

The frames built here are tiny SYNTHETIC TEST FIXTURES that exercise code paths (schema,
joins, validation). They are not IEEE-CIS data and are never used for modelling or display.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import schema


def _txn_frame(ids: list[int], dts: list[int], labelled: bool) -> pd.DataFrame:
    cols = schema.TRAIN_TRANSACTION_COLS if labelled else schema.TEST_TRANSACTION_COLS
    df = pd.DataFrame(np.nan, index=range(len(ids)), columns=cols)
    df[schema.ID_COL] = ids
    df[schema.TIME_COL] = dts
    df[schema.AMOUNT_COL] = [10.0 + i for i in range(len(ids))]
    df["ProductCD"] = "W"
    if labelled:
        df[schema.TARGET_COL] = [i % 2 for i in range(len(ids))]
    return df


def _identity_frame(ids: list[int], hyphenated: bool) -> pd.DataFrame:
    df = pd.DataFrame(np.nan, index=range(len(ids)), columns=schema.IDENTITY_COLS)
    df[schema.ID_COL] = ids
    df["DeviceType"] = "desktop"
    if hyphenated:
        df.columns = [c.replace("id_", "id-") if c.startswith("id_") else c for c in df.columns]
    return df


@pytest.fixture
def train_txn() -> pd.DataFrame:
    return _txn_frame([3, 1, 2, 4], [300, 100, 200, 400], labelled=True)


@pytest.fixture
def test_txn() -> pd.DataFrame:
    return _txn_frame([10, 11], [1000, 1100], labelled=False)


@pytest.fixture
def raw_dir(tmp_path: Path, train_txn: pd.DataFrame, test_txn: pd.DataFrame) -> Path:
    """A data/raw directory laid out like the real competition download."""
    raw = tmp_path / "raw"
    raw.mkdir()
    train_txn.to_csv(raw / "train_transaction.csv", index=False)
    _identity_frame([1, 3], hyphenated=False).to_csv(raw / "train_identity.csv", index=False)
    test_txn.to_csv(raw / "test_transaction.csv", index=False)
    _identity_frame([10], hyphenated=True).to_csv(raw / "test_identity.csv", index=False)
    pd.DataFrame({schema.ID_COL: [10, 11], schema.TARGET_COL: 0.5}).to_csv(
        raw / "sample_submission.csv", index=False
    )
    return raw
