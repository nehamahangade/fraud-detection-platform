"""Batch scoring of a whole time window with the persisted model.

    python -m fraud_detection.serving.batch --window holdout [--window test ...] [--no-db]

Windows
    validation, holdout  time windows of the labelled training file (labels kept for evaluation)
    test                 the Kaggle test file: real transactions after the labelled period,
                         with NO labels. Scored here as unlabelled traffic for monitoring.
    train                features only (monitoring reference); never scored, because in-sample
                         scores say nothing about performance.

The features come from the same functions the API uses (``scorer.history_rows`` and
``scorer.feature_rows``), with every row cast to training dtypes first, so a batch score equals
the API score for the same transaction and history. For the holdout window the job also
recomputes PR-AUC and refuses to write anything if it differs from the evaluated model's.

Outputs
    data/processed/scored/<window>.parquet      id, time, attributes, probability, band, label,
                                                and the monitored model inputs (prefix ``x__``)
    data/processed/scored/<window>_raw.parquet  the raw rows sorted by id in small row groups,
                                                so the console can fetch one transaction quickly
    transaction store                           transactions + predictions (source = batch),
                                                and one scoring_runs row per job
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from fraud_detection.config import get_settings, require_writable
from fraud_detection.data import schema
from fraud_detection.evaluation.metrics import ranking_metrics
from fraud_detection.logging_utils import get_logger
from fraud_detection.models.registry import ModelBundle, load_bundle
from fraud_detection.serving.scorer import (
    HISTORY_INPUTS,
    conform,
    feature_rows,
    history_rows,
    risk_band,
    training_dtypes,
)
from fraud_detection.serving.store import TransactionStore

log = get_logger(__name__)

LABELLED_WINDOWS = ("train", "validation", "holdout")
WINDOWS = (*LABELLED_WINDOWS, "test")
#: Attributes kept next to each score for filtering and grouping in the console.
ATTRIBUTES = [
    schema.ID_COL,
    schema.TIME_COL,
    schema.AMOUNT_COL,
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "DeviceType",
    "has_identity",
]
N_MONITORED = 30
CHUNK = 60_000


def scored_dir(settings=None) -> Path:
    s = settings or get_settings()
    return s.processed_dir / "scored"


def monitored_inputs(bundle: ModelBundle, settings=None, n: int = N_MONITORED) -> list[str]:
    """Model inputs to monitor for drift: the top ``n`` by mean |SHAP| on the holdout sample.

    Falls back to the first ``n`` model inputs when the explainability outputs are absent.
    """
    s = settings or get_settings()
    path = s.reports_dir / "explainability" / "global_importance.csv"
    names = bundle.feature_names
    if path.is_file():
        ranked = [f for f in pd.read_csv(path)["feature"] if f in set(names)]
        if ranked:
            return ranked[:n]
    return names[:n]


def window_frames(window: str, settings=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(target rows of the window, earlier rows' HISTORY_INPUTS), both sorted by time then id."""
    s = settings or get_settings()
    order = [schema.TIME_COL, schema.ID_COL]
    if window in LABELLED_WINDOWS:
        raw = pd.read_parquet(s.interim_dir / "train_merged.parquet")
        manifest = pd.read_parquet(s.processed_dir / "split_manifest.parquet")
        raw = raw.merge(manifest, on=schema.ID_COL, how="inner", validate="one_to_one")
        before = LABELLED_WINDOWS[: LABELLED_WINDOWS.index(window)]
        past = raw.loc[raw["window"].isin(before), HISTORY_INPUTS]
        target = raw[raw["window"] == window].drop(columns="window")
    elif window == "test":
        past = pd.read_parquet(s.interim_dir / "train_merged.parquet", columns=HISTORY_INPUTS)
        target = pd.read_parquet(s.interim_dir / "test_merged.parquet")
    else:
        raise ValueError(f"window must be one of {WINDOWS}")
    target = target.sort_values(order, kind="mergesort").reset_index(drop=True)
    past = past.sort_values(order, kind="mergesort").reset_index(drop=True)
    return target, past


def score_window(
    bundle: ModelBundle, window: str, settings=None, chunk: int = CHUNK
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score (or, for train, only featurise) a window.

    Returns (snapshot, raw target rows). The snapshot has ATTRIBUTES, ``isFraud`` for labelled
    windows, ``probability``/``band``/``flagged`` (not for train) and ``x__<input>`` columns.
    """
    s = settings or get_settings()
    dtypes = training_dtypes(bundle)
    target, past = window_frames(window, s)
    hist = history_rows(
        conform(target[HISTORY_INPUTS], dtypes, columns=HISTORY_INPUTS),
        conform(past, dtypes, columns=HISTORY_INPUTS),
    )
    keep = monitored_inputs(bundle, s)
    parts = []
    for start in range(0, len(target), chunk):
        part = conform(target.iloc[start : start + chunk], dtypes)
        X = bundle.transform(feature_rows(part, hist.iloc[start : start + chunk]))
        snap = part[[c for c in ATTRIBUTES if c in part.columns]].copy()
        if schema.TARGET_COL in target.columns:
            snap[schema.TARGET_COL] = target[schema.TARGET_COL].iloc[start : start + chunk].to_numpy()
        if window != "train":
            snap["probability"] = bundle.probability(X)
        for f in keep:
            snap[f"x__{f}"] = X[f].to_numpy()
        parts.append(snap)
        log.info("batch_chunk", window=window, rows=start + len(part), of=len(target))
    out = pd.concat(parts, ignore_index=True)
    if window != "train":
        thr = bundle.threshold
        out["band"] = [risk_band(p, thr) for p in out["probability"]]
        out["flagged"] = out["probability"] >= thr
    return out, target


def _check_holdout(bundle: ModelBundle, snap: pd.DataFrame) -> dict:
    """Recompute holdout PR-AUC; a mismatch means the features differ from the evaluated ones."""
    got = ranking_metrics(snap[schema.TARGET_COL].to_numpy(), snap["probability"].to_numpy())
    want = bundle.metadata["holdout"]["pr_auc"]
    if abs(got["pr_auc"] - want) > 1e-6:
        raise AssertionError(
            f"holdout PR-AUC from batch scoring ({got['pr_auc']:.6f}) differs from the evaluated "
            f"model ({want:.6f}); nothing was written"
        )
    return {"pr_auc": got["pr_auc"], "stored_pr_auc": want}


def write_outputs(window: str, snap: pd.DataFrame, raw: pd.DataFrame, settings=None) -> None:
    d = scored_dir(settings)
    d.mkdir(parents=True, exist_ok=True)
    snap.to_parquet(d / f"{window}.parquet", index=False)
    if window != "train":  # per-transaction lookup for the console (one row group read per id)
        raw.sort_values(schema.ID_COL).to_parquet(
            d / f"{window}_raw.parquet", index=False, row_group_size=4000
        )


def main(windows: list[str], use_db: bool = True) -> None:
    require_writable("Batch scoring")
    s = get_settings()
    bundle = load_bundle()
    store = TransactionStore.from_url(s.database_url) if use_db else None
    if store is not None:
        store.create_schema() if s.database_url.startswith("sqlite") else store.ping()
        store.register_model(
            bundle.version,
            bundle.config.family,
            bundle.threshold,
            bundle.metadata.get("holdout", {}),
            notes="metrics measured on the temporal holdout window",
        )
    for window in windows:
        started = datetime.now(UTC)
        t0 = time.perf_counter()
        snap, raw = score_window(bundle, window, s)
        summary: dict = {"seconds": round(time.perf_counter() - t0, 1)}
        if window == "holdout":
            summary["check"] = _check_holdout(bundle, snap)
        write_outputs(window, snap, raw, s)
        if store is not None and window != "train":
            split = window  # validation / holdout / test
            store.load_history(raw.assign(has_identity=raw["has_identity"].astype(int)), split=split)
            store.save_batch_predictions(snap, bundle.version)
            store.record_scoring_run(
                window=window,
                model_version=bundle.version,
                started_at=started,
                finished_at=datetime.now(UTC),
                rows=len(snap),
                flagged=int(snap["flagged"].sum()),
                summary=summary,
            )
        n_flag = int(snap["flagged"].sum()) if "flagged" in snap else None
        log.info("batch_done", window=window, rows=len(snap), flagged=n_flag, **summary)
        print(f"{window}: {len(snap):,} rows, flagged {n_flag}, {summary}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score whole time windows with the persisted model")
    ap.add_argument("--window", action="append", choices=WINDOWS, required=True)
    ap.add_argument("--no-db", action="store_true", help="write parquet outputs only")
    a = ap.parse_args()
    main(a.window, use_db=not a.no_db)
