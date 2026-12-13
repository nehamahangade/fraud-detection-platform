"""Run the full Phase 2 analysis on the real IEEE-CIS files.

    python -m fraud_detection.analysis.run_eda [--refresh-cache]

Reads data/raw (never modified), caches the joined frames to data/interim/*.parquet,
and writes tables to reports/eda/, figures to reports/figures/, a machine-readable
summary to reports/eda/eda_summary.json and the generated reports/data_quality_report.md.
Fraud rates are computed on the labelled train split only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.analysis import eda, leakage_audit, plots, quality
from fraud_detection.analysis.stats import population_stability_index, rate_table, wilson_interval
from fraud_detection.config import get_config, get_settings
from fraud_detection.data import schema
from fraud_detection.data.acquisition import check_raw_data
from fraud_detection.data.loading import DataNotAvailableError, load_split
from fraud_detection.data.validation import check_temporal_order, validate_transactions
from fraud_detection.logging_utils import get_logger

log = get_logger(__name__)


def load_cached(split: str, refresh: bool) -> pd.DataFrame:
    s = get_settings()
    path = s.interim_dir / f"{split}_merged.parquet"
    if path.is_file() and not refresh:
        df = pd.read_parquet(path)
        log.info("loaded_cache", split=split, path=str(path), rows=len(df))
        return df
    df = load_split(s.raw_dir, split)  # type: ignore[arg-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("wrote_cache", split=split, path=str(path), rows=len(df))
    return df


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    return str(o)


def main(refresh: bool = False) -> dict:
    t0 = time.time()
    settings, cfg = get_settings(), get_config()
    status = check_raw_data(settings.raw_dir)
    if not status.ready_for_training:
        raise DataNotAvailableError(
            "IEEE-CIS files not ready; run python -m fraud_detection.data.acquisition"
        )

    out_tab = settings.reports_dir / "eda"
    out_fig = settings.reports_dir / "figures"
    out_tab.mkdir(parents=True, exist_ok=True)
    plots.apply_style()
    S: dict = {}  # summary
    figs: list[str] = []

    def table(df: pd.DataFrame, name: str) -> pd.DataFrame:
        df.to_csv(out_tab / f"{name}.csv", index=False)
        return df

    def fig(f, name: str) -> None:
        plots.save(f, out_fig / f"{name}.png")
        figs.append(f"{name}.png")

    train = eda.add_time_columns(load_cached("train", refresh))
    test = eda.add_time_columns(load_cached("test", refresh))
    y = train[schema.TARGET_COL]
    base = float(y.mean())
    feature_cols = [
        c for c in train.columns if c in test.columns and schema.feature_group(c) not in ("key", "engineered")
    ]

    # ------------------------------------------------------------------ overview
    S["overview"] = {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_cols_merged": int(train.shape[1] - 4),
        "test_cols_merged": int(test.shape[1] - 4),
        "raw_feature_columns": len(feature_cols),
        "fraud_count": int(y.sum()),
        "legit_count": int((1 - y).sum()),
        "fraud_rate": base,
        "fraud_rate_ci95": [float(v) for v in wilson_interval(y.sum(), len(y))],
        "train_days": int(train["day"].nunique()),
        "test_days": int(test["day"].nunique()),
    }

    # ------------------------------------------------------------- data quality
    S["validation"] = {
        "train": [vars(i) for i in validate_transactions(train, "train", True).issues] or "passed",
        "test": [vars(i) for i in validate_transactions(test, "test", False).issues] or "passed",
        "temporal_order": [vars(i) for i in check_temporal_order(train, test).issues] or "passed",
    }
    prof_tr = quality.profile_columns(train.drop(columns=["day", "week", "rel_hour", "rel_weekday"]))
    prof_te = quality.profile_columns(test.drop(columns=["day", "week", "rel_hour", "rel_weekday"]))
    prof = prof_tr.merge(
        prof_te[["column", "pct_missing", "n_unique"]], on="column", how="left", suffixes=("_train", "_test")
    )
    table(prof, "column_profile")
    S["quality"] = {
        "constant_columns_train": prof.loc[prof["is_constant"], "column"].tolist(),
        "near_constant_columns_train": prof.loc[
            prof["is_near_constant"] & ~prof["is_constant"], "column"
        ].tolist(),
        "columns_over_90pct_missing_train": prof.loc[prof["pct_missing_train"] > 90, "column"].tolist(),
        "columns_fully_present_train": int((prof["pct_missing_train"] == 0).sum()),
        "columns_with_negative_values": prof.loc[prof["n_negative"] > 0, ["column", "n_negative"]].to_dict(
            orient="records"
        ),
        "object_columns": prof.loc[prof["dtype"] == "object", "column"].tolist(),
    }

    # duplicates
    raw_txn = pd.read_csv(settings.raw_dir / "train_transaction.csv")  # exact raw rows, not the joined frame
    dups = quality.find_duplicate_rows(raw_txn, target=schema.TARGET_COL)
    dsum = quality.summarize_duplicate_groups(dups)
    dup_detail = dups[
        [
            "dup_group",
            schema.ID_COL,
            schema.TARGET_COL,
            schema.TIME_COL,
            schema.AMOUNT_COL,
            "ProductCD",
            "card1",
            "card4",
            "card6",
            "addr1",
            "P_emaildomain",
        ]
    ]
    table(dup_detail, "duplicate_train_transactions")
    dup_ids = dups[schema.ID_COL].tolist()
    dup_in_identity = train.loc[train[schema.ID_COL].isin(dup_ids), [schema.ID_COL, "has_identity"]]
    S["duplicates"] = {
        "groups": dsum.to_dict(orient="records"),
        "n_rows_involved": int(len(dups)),
        "has_identity": dup_in_identity.to_dict(orient="records"),
        "nonnull_feature_columns_in_dup_rows": int(dups.drop(columns=["dup_group"]).notna().all().sum()),
    }
    del raw_txn
    # identity-table duplicates (feature-identical, distinct TransactionIDs)
    id_cols = [c for c in train.columns if schema.feature_group(c) in ("identity", "device")]
    tr_id = train.loc[train["has_identity"] == 1, id_cols]
    S["duplicates"]["identity_rows_sharing_full_profile_train"] = int(tr_id.duplicated(keep=False).sum())

    # ------------------------------------------------------------------ time
    daily = table(eda.daily_volume(train, test), "daily_volume")
    wk = rate_table(train, "week").rename(columns={"week": "week"})
    wk["day_mid"] = wk["week"] * 7 + 3
    table(wk, "weekly_fraud_rate")
    fig(plots.fig_volume_and_rate(daily, wk, base), "eda_01_volume_and_fraud_rate")
    hour = table(rate_table(train, "rel_hour"), "fraud_rate_by_relative_hour")
    fig(plots.fig_hour(hour, base), "eda_03_relative_hour")
    wday = table(rate_table(train, "rel_weekday"), "fraud_rate_by_relative_weekday")
    S["time"] = {
        "weekly_rate_min": float(wk.loc[wk["n"] > 1000, "rate"].min()),
        "weekly_rate_max": float(wk.loc[wk["n"] > 1000, "rate"].max()),
        "hour_rate_min": hour.loc[hour["rate"].idxmin(), ["rel_hour", "rate", "n"]].to_dict(),
        "hour_rate_max": hour.loc[hour["rate"].idxmax(), ["rel_hour", "rate", "n"]].to_dict(),
        "hour_volume_min": hour.loc[hour["n"].idxmin(), ["rel_hour", "n"]].to_dict(),
        "weekday_rate_range": [float(wday["rate"].min()), float(wday["rate"].max())],
        "daily_txn_train_median": float(daily.loc[daily["split"] == "train", "n"].median()),
        "daily_txn_test_median": float(daily.loc[daily["split"] == "test", "n"].median()),
    }

    # windows (config fractions)
    v = cfg.validation
    win = eda.temporal_windows(train, (v.train_fraction, v.validation_fraction, v.holdout_fraction))
    ws = table(eda.window_summary(train, win), "temporal_windows")
    fig(plots.fig_windows(ws, base), "eda_12_temporal_windows")
    S["windows"] = ws.to_dict(orient="records")

    # ------------------------------------------------------------------ amount
    abc = eda.amount_by_class(train)
    abc.reset_index().to_csv(out_tab / "amount_by_class.csv", index=False)
    dec = table(eda.amount_decile_rates(train), "fraud_rate_by_amount_decile")
    prec = table(eda.amount_precision(train), "fraud_rate_by_amount_precision")
    fig(plots.fig_amount(train, dec, base), "eda_02_amount")
    S["amount"] = {
        "by_class": abc[["mean", "25%", "50%", "75%", "99%", "max"]].to_dict(orient="index"),
        "decile_rates": dec[["amount_bin", "n", "rate"]].to_dict(orient="records"),
        "precision_rates": prec[["amount_precision", "n", "rate", "ci_low", "ci_high"]].to_dict(
            orient="records"
        ),
        "train_max": float(train[schema.AMOUNT_COL].max()),
        "test_max": float(test[schema.AMOUNT_COL].max()),
        "psi_train_test": population_stability_index(train[schema.AMOUNT_COL], test[schema.AMOUNT_COL]),
    }

    # ------------------------------------------------------------- categorical
    cat_tables = {
        "ProductCD": rate_table(train, "ProductCD"),
        "card4": rate_table(train, "card4"),
        "card6": rate_table(train, "card6", min_count=100),
        "DeviceType": rate_table(train, "DeviceType"),
        "P_emaildomain": rate_table(train, "P_emaildomain", min_count=2000, top_n=12),
        "R_emaildomain": rate_table(train, "R_emaildomain", min_count=2000, top_n=12),
    }
    for k, t in cat_tables.items():
        table(t, f"fraud_rate_by_{k}")
    fig(
        plots.fig_small_multiple_rates(
            cat_tables,
            base,
            ncols=3,
            title="Fraud rate by categorical feature (train)",
            subtitle=(
                "Dashed line = overall rate. Whiskers = 95% Wilson CI. "
                "Email domains: ≥2,000 rows, others folded."
            ),
        ),
        "eda_04_categorical_rates",
    )
    m_tables = {c: rate_table(train, c) for c in schema.M_COLS}
    for k, t in m_tables.items():
        table(t, f"fraud_rate_by_{k}")
    fig(
        plots.fig_small_multiple_rates(
            m_tables,
            base,
            ncols=3,
            title="Fraud rate by match flags M1–M9 (train)",
            subtitle=(
                "Provider describes M as match checks (e.g. name on card vs address). "
                "'<missing>' kept as a level."
            ),
        ),
        "eda_05_match_flags",
    )
    card = prof.loc[
        prof["column"].isin(schema.CATEGORICAL_COLS),
        ["column", "n_unique_train", "n_unique_test", "pct_missing_train", "pct_missing_test"],
    ]
    table(card, "categorical_cardinality")

    def _cat_summary(t: pd.DataFrame, col: str) -> list:
        return t[[col, "n", "rate", "ci_low", "ci_high"]].to_dict(orient="records")

    S["categorical"] = {k: _cat_summary(t, k) for k, t in {**cat_tables, **m_tables}.items()}
    # categories present in test but never in train
    unseen = {}
    for c in [
        "ProductCD",
        "card4",
        "card6",
        "P_emaildomain",
        "R_emaildomain",
        "DeviceType",
        "DeviceInfo",
        "id_30",
        "id_31",
        "id_33",
        "card1",
        "addr1",
    ]:
        tr_vals = set(train[c].dropna().unique())
        te = test[c].dropna()
        mask = ~te.isin(tr_vals)
        unseen[c] = {
            "n_test_values_unseen": int(te[mask].nunique()),
            "pct_test_rows_unseen": float(mask.sum() / len(test) * 100),
        }
    S["categorical"]["test_values_unseen_in_train"] = unseen
    table(pd.DataFrame(unseen).T.reset_index(names="column"), "test_categories_unseen_in_train")

    # ---------------------------------------------------------------- identity
    cov = table(eda.identity_coverage(train, test), "identity_coverage")
    strat = eda.identity_fraud_stratified(train, "ProductCD")
    table(strat["by_stratum"], "fraud_rate_by_product_and_identity")
    cov_prod = table(eda.identity_coverage_by(train, test, "ProductCD"), "identity_coverage_by_product")
    fig(plots.fig_identity_by_product(strat["by_stratum"], cov_prod), "eda_06_identity_by_product")
    cov_t_tr = eda.identity_coverage_over_time(train)
    cov_t_te = eda.identity_coverage_over_time(test)
    fig(plots.fig_identity_over_time(cov_t_tr, cov_t_te), "eda_07_identity_over_time")
    dev = rate_table(train, ["DeviceType"]).query("DeviceType != '<missing>'")
    S["identity"] = {
        "coverage": cov.to_dict(orient="records"),
        "crude_rates": strat["crude"][
            ["has_identity", "n", "positives", "rate", "ci_low", "ci_high"]
        ].to_dict(orient="records"),
        "by_product": strat["by_stratum"][
            ["ProductCD", "has_identity", "n", "rate", "ci_low", "ci_high"]
        ].to_dict(orient="records"),
        "standardised": strat["standardised"],
        "coverage_by_product": cov_prod.to_dict(orient="records"),
        "weekly_coverage_train_range": [
            float(cov_t_tr["pct_with_identity"].min()),
            float(cov_t_tr["pct_with_identity"].max()),
        ],
        "weekly_coverage_test_range": [
            float(cov_t_te["pct_with_identity"].min()),
            float(cov_t_te["pct_with_identity"].max()),
        ],
        "device_type_rates": dev[["DeviceType", "n", "rate"]].to_dict(orient="records"),
        "pct_identity_rows_missing_DeviceType": float(
            train.loc[train["has_identity"] == 1, "DeviceType"].isna().mean() * 100
        ),
    }

    # ------------------------------------------------------------- missingness
    miss = table(eda.missingness_by_group_and_split(train, test), "missingness_by_column")
    fig(plots.fig_missing_by_group(miss), "eda_08_missingness_by_family")
    both = pd.concat([train.drop(columns=[schema.TARGET_COL]), test], ignore_index=True)
    mot = eda.missingness_over_time(both, "week")
    table(mot, "missingness_by_family_by_week")
    fig(plots.fig_missing_over_time(mot, int(test["week"].min())), "eda_09_missingness_over_time")
    del both
    vpat = quality.missing_pattern_groups(train, schema.V_COLS)
    table(vpat.assign(columns=vpat["columns"].map(lambda c: " ".join(c))), "v_missingness_patterns")
    dpat = quality.missing_pattern_groups(train, schema.D_COLS + schema.C_COLS + schema.M_COLS)
    mvp = table(eda.missing_vs_present_rates(train, feature_cols), "fraud_rate_missing_vs_present")
    big_shift = miss.loc[miss["delta_pct_points"].abs() >= 10].sort_values(
        "delta_pct_points", key=np.abs, ascending=False
    )
    S["missingness"] = {
        "mean_pct_missing_train_all_features": float(miss["pct_missing_train"].mean()),
        "by_family": miss.groupby("feature_group")[["pct_missing_train", "pct_missing_test"]]
        .mean()
        .round(2)
        .to_dict(orient="index"),
        "v_columns_distinct_missing_patterns": int(len(vpat)),
        "v_pattern_sizes": vpat[["n_columns", "pct_missing"]].to_dict(orient="records"),
        "dcm_distinct_missing_patterns": int(len(dpat)),
        "columns_missing_shift_10pp_or_more": big_shift[
            ["column", "pct_missing_train", "pct_missing_test", "delta_pct_points"]
        ].to_dict(orient="records"),
        "top_missing_vs_present_ratio": mvp[mvp["n_missing"] >= 1000]
        .sort_values("rate_ratio_missing_vs_present", ascending=False)
        .head(10)
        .to_dict(orient="records"),
        "bottom_missing_vs_present_ratio": mvp[mvp["n_missing"] >= 1000]
        .sort_values("rate_ratio_missing_vs_present")
        .head(10)
        .to_dict(orient="records"),
    }

    # ------------------------------------------------------------ relationships
    seed = cfg.random_seed
    c_corr = train[schema.C_COLS].astype("float64").corr()
    fig(plots.fig_corr(c_corr, "Correlation among counting features C1–C14 (train)"), "eda_10_c_correlation")
    d_corr = train[schema.D_COLS].astype("float64").corr(min_periods=1000)
    table(c_corr.reset_index(names="column"), "corr_C")
    table(d_corr.reset_index(names="column"), "corr_D")
    v_red = quality.redundant_pairs(train, schema.V_COLS, threshold=0.95, seed=seed)
    table(v_red, "v_redundant_pairs_r095")
    # greedy count of V columns that would remain if one of each |r|>=0.95 pair were dropped
    keep, drop = [], set()
    for c in schema.V_COLS:
        if c in drop:
            continue
        keep.append(c)
        drop |= set(v_red.loc[v_red["a"] == c, "b"]) | set(v_red.loc[v_red["b"] == c, "a"])
    S["relationships"] = {
        "c_pairs_abs_r_ge_0_95": int(((c_corr.abs() >= 0.95).sum().sum() - len(c_corr)) / 2),
        "d_pairs_abs_r_ge_0_95": int(((d_corr.abs() >= 0.95).sum().sum() - len(d_corr)) / 2),
        "v_pairs_abs_r_ge_0_95": int(len(v_red)),
        "v_columns_after_greedy_dedup_r095": len(keep),
        "v_corr_sample_rows": min(len(train), 200_000),
    }

    # ---------------------------------------------------------------- leakage
    screen = table(leakage_audit.univariate_screen(train, feature_cols), "univariate_auc_screen")
    fig(plots.fig_univariate(screen, top=25), "eda_11_univariate_screen")
    sep = leakage_audit.time_separation(train, test)
    d_aud = table(leakage_audit.d_column_audit(train), "d_column_audit")
    key = leakage_audit.proxy_entity_key(train)
    conc = leakage_audit.entity_label_concentration(train, key)
    overlap = table(
        leakage_audit.compare_split_overlap(train, key, holdout_frac=v.holdout_fraction, seed=seed),
        "entity_overlap_temporal_vs_random",
    )
    fig(plots.fig_entity_overlap(overlap), "eda_13_entity_overlap")
    corr_dt = {
        c: float(train[c].astype("float64").corr(train[schema.TIME_COL].astype("float64")))
        for c in schema.D_COLS
    }
    S["leakage"] = {
        "max_value_auc_abs": float(screen["auc_abs"].max()),
        "max_value_auc_column": screen.loc[screen["auc_abs"].idxmax(), "column"],
        "max_missing_indicator_auc_abs": float(screen["missing_indicator_auc_abs"].max()),
        "top10": screen.head(10)[
            ["column", "auc_abs", "missing_indicator_auc_abs", "coverage", "is_categorical"]
        ].to_dict(orient="records"),
        "columns_auc_ge_0_9": screen.loc[screen["best_auc_abs"] >= 0.9, "column"].tolist(),
        "time_separation": sep,
        "d_columns_with_negatives": d_aud.loc[
            d_aud["n_negative"] > 0, ["column", "n_negative", "min"]
        ].to_dict(orient="records"),
        "d_corr_with_TransactionDT": corr_dt,
        "proxy_entity_concentration": conc,
        "entity_overlap": overlap.to_dict(orient="records"),
        "proxy_key_missing_pct": float(key.isna().mean() * 100),
    }

    # ---------------------------------------------------------------- drift
    psi = pd.DataFrame(
        [
            {
                "column": c,
                "feature_group": schema.feature_group(c),
                "psi": population_stability_index(train[c], test[c]),
            }
            for c in feature_cols
        ]
    )
    psi = table(psi.sort_values("psi", ascending=False).reset_index(drop=True), "psi_train_vs_test")
    fig(plots.fig_psi(psi, top=20), "eda_14_psi_train_test")
    S["drift"] = {
        "n_psi_ge_0_25": int((psi["psi"] >= 0.25).sum()),
        "n_psi_0_1_to_0_25": int(psi["psi"].between(0.1, 0.25).sum()),
        "n_features": int(len(psi)),
        "top10": psi.head(10).to_dict(orient="records"),
        "psi_by_family_median": psi.groupby("feature_group")["psi"].median().round(4).to_dict(),
    }

    S["figures"] = figs
    S["runtime_seconds"] = round(time.time() - t0, 1)
    with open(out_tab / "eda_summary.json", "w") as fh:
        json.dump(S, fh, indent=2, default=_json_default)
    write_quality_report(S, prof, settings.reports_dir / "data_quality_report.md")
    log.info("eda_complete", seconds=S["runtime_seconds"], figures=len(figs))
    return S


def write_quality_report(S: dict, prof: pd.DataFrame, path: Path) -> None:
    """Generated, numbers-only data-quality report."""
    o, q, d = S["overview"], S["quality"], S["duplicates"]
    fam = (
        prof[prof["feature_group"] != "key"]
        .groupby("feature_group")
        .agg(
            columns=("column", "size"),
            mean_pct_missing=("pct_missing_train", "mean"),
            max_pct_missing=("pct_missing_train", "max"),
            fully_present=("pct_missing_train", lambda s: int((s == 0).sum())),
        )
        .round(2)
        .reset_index()
    )
    lines = [
        "# Data quality report — IEEE-CIS (generated)",
        "",
        "Generated by `python -m fraud_detection.analysis.run_eda` from the raw files in `data/raw/`.",
        "Every number below is computed from the data.",
        "",
        "## Shape",
        f"- train (transaction ⟕ identity): {o['train_rows']:,} rows × {o['train_cols_merged']} columns",
        f"- test  (transaction ⟕ identity): {o['test_rows']:,} rows × {o['test_cols_merged']} columns",
        f"- fraud: {o['fraud_count']:,} of {o['train_rows']:,} train rows = {o['fraud_rate']:.4%} "
        f"(95% CI {o['fraud_rate_ci95'][0]:.4%}–{o['fraud_rate_ci95'][1]:.4%}); test has no labels",
        "",
        "## Contract validation",
        f"- train: {S['validation']['train']}",
        f"- test: {S['validation']['test']}",
        f"- train/test temporal order: {S['validation']['temporal_order']}",
        "",
        "## Missingness by feature family (train)",
        "",
        fam.to_markdown(index=False),
        "",
        f"- columns with no missing values: {q['columns_fully_present_train']}",
        f"- columns >90% missing: {len(q['columns_over_90pct_missing_train'])} — "
        f"{', '.join(q['columns_over_90pct_missing_train'])}",
        "",
        "## Constant / near-constant columns (train, non-missing values)",
        f"- constant: {q['constant_columns_train'] or 'none'}",
        f"- ≥99% one value: {len(q['near_constant_columns_train'])} — "
        f"{', '.join(q['near_constant_columns_train'])}",
        "",
        "## Negative values",
        ", ".join(f"{r['column']} ({r['n_negative']:,})" for r in q["columns_with_negative_values"])
        or "none",
        "",
        "## Duplicates",
        f"- train_transaction rows identical except TransactionID: {d['n_rows_involved']} rows in "
        f"{len(d['groups'])} group(s)",
    ]
    for g in d["groups"]:
        lines.append(
            f"  - TransactionIDs {g['transaction_ids']} → isFraud {g['labels']} "
            f"(labels agree: {g['labels_agree']})"
        )
    lines += [
        f"- identity rows whose full identity/device profile is shared with another row (train): "
        f"{d['identity_rows_sharing_full_profile_train']:,} — expected for repeat devices, not an error",
        "",
        "## Categories in test never seen in train",
        "",
        pd.DataFrame(S["categorical"]["test_values_unseen_in_train"]).T.round(3).to_markdown(),
        "",
        "## Missingness shift train → test (|Δ| ≥ 10 percentage points)",
        "",
        (
            pd.DataFrame(S["missingness"]["columns_missing_shift_10pp_or_more"])
            .round(2)
            .to_markdown(index=False)
            if S["missingness"]["columns_missing_shift_10pp_or_more"]
            else "none"
        ),
        "",
        "Full per-column profile: `reports/eda/column_profile.csv`.",
        "",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--refresh-cache", action="store_true", help="rebuild data/interim parquet from raw CSVs")
    main(refresh=ap.parse_args().refresh_cache)
