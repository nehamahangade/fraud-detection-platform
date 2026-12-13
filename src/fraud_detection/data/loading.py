"""Load and join IEEE-CIS transaction and identity tables.

Identity rows exist for only a subset of transactions, so the join is a LEFT join from
transactions: no transaction is dropped, and missing identity is itself information.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from fraud_detection.data import schema
from fraud_detection.logging_utils import get_logger

log = get_logger(__name__)

Split = Literal["train", "test"]


class DataNotAvailableError(FileNotFoundError):
    """Raised when a required raw file is missing. Message points to the acquisition guide."""


def _require(path: Path) -> Path:
    if not path.is_file():
        raise DataNotAvailableError(
            f"{path} not found. FraudLens does not ship or generate the IEEE-CIS data; "
            "see docs/dataset.md for how to obtain it."
        )
    return path


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory (float64->float32, int64->smallest int) without changing values."""
    out = df.copy()
    for col in out.select_dtypes(include=["float64"]).columns:
        out[col] = out[col].astype(np.float32)
    for col in out.select_dtypes(include=["int64"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="integer")
    return out


def load_transactions(raw_dir: Path, split: Split, nrows: int | None = None) -> pd.DataFrame:
    path = _require(raw_dir / f"{split}_transaction.csv")
    df = pd.read_csv(path, nrows=nrows)
    log.info("loaded_transactions", split=split, rows=len(df), cols=df.shape[1])
    return df


def load_identity(raw_dir: Path, split: Split) -> pd.DataFrame:
    path = _require(raw_dir / f"{split}_identity.csv")
    df = pd.read_csv(path)
    df.columns = schema.normalize_identity_columns(list(df.columns))
    log.info("loaded_identity", split=split, rows=len(df), cols=df.shape[1])
    return df


def merge_transaction_identity(txn: pd.DataFrame, ident: pd.DataFrame) -> pd.DataFrame:
    if ident[schema.ID_COL].duplicated().any():
        raise ValueError("identity table has duplicate TransactionID values; refusing to merge")
    merged = txn.merge(ident, on=schema.ID_COL, how="left", validate="one_to_one")
    if len(merged) != len(txn):
        raise AssertionError("left join changed the transaction row count")
    merged["has_identity"] = merged[schema.ID_COL].isin(ident[schema.ID_COL]).astype(np.int8)
    return merged


def load_split(raw_dir: Path, split: Split, nrows: int | None = None, downcast: bool = True) -> pd.DataFrame:
    """Load one split as a single transaction-level frame, sorted by TransactionDT."""
    txn = load_transactions(raw_dir, split, nrows=nrows)
    ident = load_identity(raw_dir, split)
    df = merge_transaction_identity(txn, ident)
    df = df.sort_values([schema.TIME_COL, schema.ID_COL], kind="mergesort").reset_index(drop=True)
    return downcast_numeric(df) if downcast else df
