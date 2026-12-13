"""Seed the transaction store with the labelled IEEE-CIS history so online history features work.

    python -m fraud_detection.serving.load_history [--until-window validation] [--create-schema]

By default it loads the train and validation windows (the period before the holdout), so
scoring holdout transactions through the API sees the same history the offline evaluation saw.
Only the columns the store needs are written; the raw files are never modified. Rows already
in the store are left as they are, so re-running is safe.
"""

from __future__ import annotations

import argparse

import pandas as pd

from fraud_detection.config import get_settings, require_writable
from fraud_detection.data import schema
from fraud_detection.logging_utils import get_logger
from fraud_detection.serving.store import TransactionStore

log = get_logger(__name__)
WINDOWS = ("train", "validation", "holdout")


def main(until_window: str = "validation", create_schema: bool = False) -> int:
    require_writable("Loading transaction history")
    s = get_settings()
    if until_window not in WINDOWS:
        raise SystemExit(f"--until-window must be one of {WINDOWS}")
    keep = set(WINDOWS[: WINDOWS.index(until_window) + 1])
    cols = [
        schema.ID_COL,
        schema.TIME_COL,
        schema.AMOUNT_COL,
        schema.TARGET_COL,
        "ProductCD",
        "card1",
        "card4",
        "card6",
        "addr1",
        "D1",
        "P_emaildomain",
        "R_emaildomain",
        "DeviceType",
        "DeviceInfo",
        "has_identity",
    ]
    df = pd.read_parquet(s.interim_dir / "train_merged.parquet", columns=cols)
    manifest = pd.read_parquet(s.processed_dir / "split_manifest.parquet")
    df = df.merge(manifest, on=schema.ID_COL, how="inner")
    df = df[df["window"].isin(keep)]
    store = TransactionStore.from_url(s.database_url)
    if create_schema:
        store.create_schema()
    n = 0
    for window in (w for w in WINDOWS if w in keep):  # split column records the time window
        n += store.load_history(df[df["window"] == window].drop(columns="window"), split=window)
    log.info("history_loaded", rows=n, windows=sorted(keep))
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Load labelled history into the transaction store")
    ap.add_argument("--until-window", default="validation", choices=WINDOWS)
    ap.add_argument("--create-schema", action="store_true", help="create tables (SQLite/dev only)")
    a = ap.parse_args()
    print(main(a.until_window, a.create_schema))
