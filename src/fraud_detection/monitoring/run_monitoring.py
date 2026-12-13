"""Monitoring report: compare scored windows with the training reference.

    python -m fraud_detection.monitoring.run_monitoring

Needs the batch outputs (python -m fraud_detection.serving.batch --window train --window
validation --window holdout --window test). Writes reports/monitoring/:

    feature_drift.csv          PSI of the monitored model inputs, each window vs the training window
    feature_drift_weekly.csv   the same per 7-day period, for the ten most important inputs
    missingness.csv            missing share of every raw column, training window vs each window
    missingness_weekly.csv     missing share per column family per 7-day period
    score_drift.csv            score PSI and alert rate per 7-day period vs the validation window
    performance_weekly.csv     labelled performance per 7-day period (labelled windows only)
    schema_check.json          the Kaggle test file checked against the training contract
    summary.json               headline status per window, with the thresholds used

References: input drift uses the training window (what the feature pipeline was fitted on);
score drift uses the validation window (out-of-sample scores, the period the threshold was
chosen on; training-window scores are in-sample and would understate normal variation).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from fraud_detection.config import get_settings, require_writable
from fraud_detection.data import schema
from fraud_detection.logging_utils import get_logger
from fraud_detection.models.registry import load_bundle
from fraud_detection.monitoring.drift import (
    MISSING_DELTA_ALERT,
    PSI_MAJOR,
    PSI_MODERATE,
    feature_drift,
    missingness_change,
    schema_check,
    score_drift,
)
from fraud_detection.monitoring.performance import DAY, labelled_performance, performance_by_period
from fraud_detection.serving.batch import scored_dir
from fraud_detection.serving.scorer import raw_columns, training_dtypes

log = get_logger(__name__)

WINDOWS = ("validation", "holdout", "test")
PERIOD_DAYS = 7
ID_LIKE = {"card1", "card2", "card3", "card5", "addr1", "addr2"}  # numeric codes, not quantities
FAMILIES = {
    "C (counts)": schema.C_COLS,
    "D (time deltas)": schema.D_COLS,
    "M (match flags)": schema.M_COLS,
    "V (Vesta features)": schema.V_COLS,
    "id (identity)": schema.IDENTITY_ID_COLS,
    "card / address": [*schema.CARD_COLS, *schema.ADDR_COLS],
    "email": schema.EMAIL_COLS,
}


def _period(dt: pd.Series, origin_day: int) -> pd.Series:
    return ((dt // DAY) - origin_day) // PERIOD_DAYS


def _raw_window(window: str, settings, columns: list[str]) -> pd.DataFrame:
    if window == "train":
        raw = pd.read_parquet(settings.interim_dir / "train_merged.parquet", columns=columns)
        man = pd.read_parquet(settings.processed_dir / "split_manifest.parquet")
        ids = man.loc[man["window"] == "train", schema.ID_COL]
        return raw[raw[schema.ID_COL].isin(ids)]
    return pd.read_parquet(scored_dir(settings) / f"{window}_raw.parquet", columns=columns)


def main() -> dict:
    require_writable("Re-running monitoring")
    s = get_settings()
    out_dir = s.reports_dir / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle()
    thr = bundle.threshold
    sd = scored_dir(s)
    snaps = {w: pd.read_parquet(sd / f"{w}.parquet") for w in ("train", *WINDOWS)}
    monitored = [c[3:] for c in snaps["train"].columns if c.startswith("x__")]
    categorical = set(bundle.builder.code_columns_) | ID_LIKE
    origin = int(snaps["train"][schema.TIME_COL].min() // DAY)

    # --- input drift: each window vs the training window
    ref_x = snaps["train"][[f"x__{c}" for c in monitored]].set_axis(monitored, axis=1)
    drift_rows = []
    weekly_rows = []
    top10 = monitored[:10]
    for w in WINDOWS:
        cur_x = snaps[w][[f"x__{c}" for c in monitored]].set_axis(monitored, axis=1)
        fd = feature_drift(ref_x, cur_x, monitored, categorical & set(monitored))
        drift_rows.append(fd.assign(window=w))
        per = _period(snaps[w][schema.TIME_COL], origin)
        for k, idx in cur_x.groupby(per).groups.items():
            part = feature_drift(ref_x, cur_x.loc[idx], top10, categorical & set(top10))
            weekly_rows.append(part.assign(window=w, period=int(k), n=len(idx)))
    pd.concat(drift_rows).to_csv(out_dir / "feature_drift.csv", index=False)
    pd.concat(weekly_rows).to_csv(out_dir / "feature_drift_weekly.csv", index=False)

    # --- raw missingness: training window vs each window, and by family per week
    cols = [c for c in raw_columns() if c not in ("has_identity",)]
    ref_raw = _raw_window("train", s, cols)
    miss_rows = []
    fam_rows = []
    for w in ("train", *WINDOWS):
        cur_raw = ref_raw if w == "train" else _raw_window(w, s, cols)
        if w != "train":
            miss_rows.append(missingness_change(ref_raw, cur_raw, cols[3:]).assign(window=w))
        per = _period(cur_raw[schema.TIME_COL], origin)
        for fam, fcols in FAMILIES.items():
            share = cur_raw[fcols].isna().mean(axis=1).groupby(per).mean()
            fam_rows += [
                {"window": w, "period": int(k), "family": fam, "missing_share": float(v)}
                for k, v in share.items()
            ]
    pd.concat(miss_rows).to_csv(out_dir / "missingness.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(out_dir / "missingness_weekly.csv", index=False)

    # --- schema check of the unlabelled test file against the training contract
    dtypes = training_dtypes(bundle)
    cats = {c: set(ref_raw[c].dropna().astype(str).unique()) for c in schema.CATEGORICAL_COLS if c in ref_raw}
    test_raw = _raw_window("test", s, [c for c in raw_columns() if c != "has_identity"])
    sc = schema_check(test_raw, {c: d for c, d in dtypes.items() if c != "has_identity"}, cats)
    (out_dir / "schema_check.json").write_text(json.dumps(sc, indent=2))
    del test_raw, ref_raw

    # --- score drift per week vs the validation window
    ref_scores = snaps["validation"]["probability"].to_numpy()
    sd_rows = []
    for w in WINDOWS:
        sn = snaps[w]
        per = _period(sn[schema.TIME_COL], origin)
        for k, part in sn.groupby(per):
            d = score_drift(ref_scores, part["probability"].to_numpy(), thr)
            d.update(window=w, period=int(k), day_from=int(part[schema.TIME_COL].min() // DAY))
            d.update(
                {f"share_{b}": float((part["band"] == b).mean()) for b in ("elevated", "high", "critical")}
            )
            sd_rows.append(d)
    pd.DataFrame(sd_rows).to_csv(out_dir / "score_drift.csv", index=False)

    # --- labelled performance per week (validation and holdout carry labels; test has none)
    perf = []
    for w in ("validation", "holdout"):
        p = performance_by_period(snaps[w], thr, PERIOD_DAYS)
        perf.append(p.assign(window=w))
    pd.concat(perf).to_csv(out_dir / "performance_weekly.csv", index=False)

    # --- summary
    fd_all = pd.concat(drift_rows)
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_version": bundle.version,
        "threshold": thr,
        "period_days": PERIOD_DAYS,
        "monitored_inputs": monitored,
        "references": {"inputs": "train window", "scores": "validation window"},
        "thresholds": {
            "psi_moderate": PSI_MODERATE,
            "psi_major": PSI_MAJOR,
            "missing_delta_alert": MISSING_DELTA_ALERT,
        },
        "windows": {},
        "schema_check_ok": sc["ok"],
    }
    for w in WINDOWS:
        fw = fd_all[fd_all["window"] == w]
        sdw = score_drift(ref_scores, snaps[w]["probability"].to_numpy(), thr)
        perf_w = labelled_performance(snaps[w], thr, float(snaps[w][schema.TIME_COL].max()), 0)
        summary["windows"][w] = {
            "rows": int(len(snaps[w])),
            "day_from": int(snaps[w][schema.TIME_COL].min() // DAY),
            "day_to": int(snaps[w][schema.TIME_COL].max() // DAY),
            "inputs_by_status": fw["status"].value_counts().to_dict(),
            "max_input_psi": float(fw["psi"].max()),
            "missing_columns_flagged": int(pd.concat(miss_rows).query("window == @w")["flagged"].sum()),
            "score_drift": sdw,
            "labelled_performance": {
                k: v
                for k, v in perf_w.items()
                if k in ("status", "available", "pending", "pr_auc", "roc_auc", "precision", "recall", "ece")
            },
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log.info("monitoring_written", dir=str(out_dir))
    return summary


if __name__ == "__main__":
    res = main()
    for w, v in res["windows"].items():
        print(
            w,
            v["inputs_by_status"],
            f"score PSI {v['score_drift']['psi']:.3f}",
            f"alert rate {v['score_drift']['alert_rate_cur']:.3f}",
            v["labelled_performance"].get("status"),
            np.round(v["labelled_performance"].get("pr_auc", np.nan), 4),
        )
