"""Phase 3 experiment: features -> candidates -> locked selection -> calibration -> threshold
-> one-time holdout evaluation -> stability / gap / unseen-customer analyses -> persistence.

    python -m fraud_detection.models.experiment            # full run (~1 h on a laptop)
    python -m fraud_detection.models.experiment --quick    # smoke test on a row subsample;
                                                           # writes to reports/model_quick, no model saved

Protocol (see docs/methodology.md):
* Chronological 70/15/15 windows over the labelled file. The official Kaggle test file has no
  labels and is not used here at all.
* Everything learned from data (feature vocabularies, frequency maps, column selection,
  imputation, scaling, resampling) is fitted on the TRAINING window only.
* Validation is used for early stopping, model selection, calibration and the threshold.
* The holdout window is scored only after the selection is written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraud_detection import __version__  # noqa: E402
from fraud_detection.analysis.eda import temporal_windows  # noqa: E402
from fraud_detection.analysis.plots import save  # noqa: E402
from fraud_detection.config import PROJECT_ROOT, get_config, get_settings, project_relative  # noqa: E402
from fraud_detection.data import schema  # noqa: E402
from fraud_detection.data.loading import load_split  # noqa: E402
from fraud_detection.evaluation import plots as eplots  # noqa: E402
from fraud_detection.evaluation.calibration import ScoreCalibrator, compare_calibrators  # noqa: E402
from fraud_detection.evaluation.metrics import (  # noqa: E402
    CostAssumptions,
    bootstrap_ci,
    choose_threshold,
    hypothetical_cost,
    probability_metrics,
    ranking_metrics,
    reliability_table,
    threshold_metrics,
    threshold_sweep,
)
from fraud_detection.features.definitions import match_spec, render_catalog  # noqa: E402
from fraud_detection.features.engineering import build_feature_frame, d1_anchor, entity_key  # noqa: E402
from fraud_detection.features.leakage import assert_no_leakage, assert_time_ordered_split  # noqa: E402
from fraud_detection.features.pipeline import FORBIDDEN, FeatureBuilder  # noqa: E402
from fraud_detection.logging_utils import get_logger  # noqa: E402
from fraud_detection.models.zoo import ModelConfig, build_pipeline, fit_pipeline, predict_score  # noqa: E402

log = get_logger(__name__)

STAGE1: list[ModelConfig] = [
    ModelConfig("logreg", "none"),
    ModelConfig("logreg", "class_weight"),
    ModelConfig("logreg", "undersample"),
    ModelConfig("logreg", "smote"),
    ModelConfig("random_forest", "none"),
    ModelConfig("random_forest", "class_weight"),
    ModelConfig("random_forest", "undersample"),
    ModelConfig("xgboost", "none"),
    ModelConfig("xgboost", "class_weight"),
    ModelConfig("xgboost", "undersample"),
    ModelConfig("isolation_forest", "none"),
]
#: Stage 2: a small, pre-declared neighbourhood around each family's best stage-1 strategy.
STAGE2_PARAMS: dict[str, list[dict]] = {
    "logreg": [{"C": 1.0}, {"C": 0.01}],
    "xgboost": [{"max_depth": 6}, {"max_depth": 10, "min_child_weight": 3}, {"colsample_bytree": 0.3}],
    "random_forest": [{"min_samples_leaf": 5}],
}


# ----------------------------------------------------------------------------- helpers


def _mlflow_setup(out_dir: Path) -> str:
    """Track to the configured URI; a local file store (``file:./mlruns``) becomes SQLite.

    MLflow >= 3.x refuses new runs in the plain file store, so a local file URI is mapped to
    ``sqlite:///<project>/mlruns/mlflow.db`` with artifacts under ``mlruns/artifacts`` (both
    git-ignored). Any other URI (e.g. a tracking server) is used unchanged.
    """
    uri = get_settings().mlflow_tracking_uri
    artifacts = None
    if uri.startswith("file:"):
        root = (PROJECT_ROOT / "mlruns").resolve()
        root.mkdir(exist_ok=True)
        uri = f"sqlite:///{root / 'mlflow.db'}"
        artifacts = (root / "artifacts").as_uri()
    mlflow.set_tracking_uri(uri)
    name = "fraudlens-phase3" + ("-quick" if "quick" in out_dir.name else "")
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=artifacts)
    mlflow.set_experiment(name)
    return uri


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable))


def _infer_ms_per_1k(pipe, cfg, X) -> float:
    t0 = time.perf_counter()
    predict_score(pipe, cfg, X)
    return (time.perf_counter() - t0) / len(X) * 1000 * 1000


def _fit_eval(cfg, builder, Xtr, ytr, Xva, yva, n_boot, seed):
    pipe = build_pipeline(cfg, builder, ytr, seed=seed)
    info = fit_pipeline(pipe, cfg, Xtr, ytr, Xva, yva)
    s = predict_score(pipe, cfg, Xva)
    ms = _infer_ms_per_1k(pipe, cfg, Xva)
    rm = ranking_metrics(yva, s)
    lo, hi = bootstrap_ci(yva, s, n_boot=n_boot, seed=seed)
    row = {
        "label": cfg.label,
        "family": cfg.family,
        "strategy": cfg.strategy,
        "params": json.dumps(cfg.params),
        "val_pr_auc": rm["pr_auc"],
        "val_pr_auc_ci_low": lo,
        "val_pr_auc_ci_high": hi,
        "val_roc_auc": rm["roc_auc"],
        "val_base_rate": rm["base_rate"],
        "fit_seconds": info["fit_seconds"],
        "infer_ms_per_1k": ms,
        "best_iteration": info.get("best_iteration"),
    }
    return pipe, s, row


# --------------------------------------------------------------------------------- main


def main(quick: bool = False) -> dict:
    t_start = time.time()
    settings, cfg = get_settings(), get_config()
    seed = cfg.random_seed
    n_boot = int(cfg.selection.get("bootstrap_resamples", 200)) if not quick else 30
    ca = cfg.evaluation.cost_assumptions
    base_costs = CostAssumptions(alert_cost=float(ca["alert_cost"]))
    out = settings.reports_dir / ("model_quick" if quick else "model")
    fig_dir = out / "figures" if quick else settings.reports_dir / "figures"
    if out.exists() and quick:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    S_uri = _mlflow_setup(out)
    S: dict = {
        "started_utc": datetime.now(UTC).isoformat(),
        "quick": quick,
        "package_version": __version__,
        "mlflow_uri": project_relative(S_uri),
    }

    # ------------------------------------------------------------ data + features
    cache = settings.interim_dir / "train_merged.parquet"
    raw = pd.read_parquet(cache) if cache.is_file() else load_split(settings.raw_dir, "train")
    raw = raw.sort_values([schema.TIME_COL, schema.ID_COL], kind="mergesort").reset_index(drop=True)
    if quick:
        raw = raw[raw[schema.ID_COL] % 8 == 0].reset_index(drop=True)
    t0 = time.perf_counter()
    feats = build_feature_frame(raw)
    raw_cols = list(raw.columns)
    del raw  # the feature frame keeps every raw column; one copy is enough on a 16 GB laptop
    S["feature_frame_seconds"] = time.perf_counter() - t0
    window = temporal_windows(
        feats,
        (cfg.validation.train_fraction, cfg.validation.validation_fraction, cfg.validation.holdout_fraction),
    )
    m_tr, m_va, m_ho = (
        (window == "train").to_numpy(),
        (window == "validation").to_numpy(),
        (window == "holdout").to_numpy(),
    )
    dt = feats[schema.TIME_COL]
    assert_time_ordered_split(dt[m_tr].max(), dt[m_va].min(), "train->validation")
    assert_time_ordered_split(dt[m_va].max(), dt[m_ho].min(), "validation->holdout")
    if not quick:
        settings.processed_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({schema.ID_COL: feats[schema.ID_COL], "window": window}).to_parquet(
            settings.processed_dir / "split_manifest.parquet", index=False
        )
    y = feats[schema.TARGET_COL].to_numpy().astype(int)
    amount = feats[schema.AMOUNT_COL].to_numpy().astype(float)
    S["windows"] = {
        w: {
            "rows": int((window == w).sum()),
            "fraud": int(y[(window == w).to_numpy()].sum()),
            "dt_min": int(dt[(window == w).to_numpy()].min()),
            "dt_max": int(dt[(window == w).to_numpy()].max()),
        }
        for w in ("train", "validation", "holdout")
    }

    t0 = time.perf_counter()
    builder = FeatureBuilder(random_state=seed).fit(feats[m_tr])
    S["builder_fit_seconds"] = time.perf_counter() - t0
    assert_no_leakage(builder.feature_names_, extra_forbidden=FORBIDDEN)
    Xtr, Xva, Xho = (builder.transform(feats[m]) for m in (m_tr, m_va, m_ho))
    ytr, yva, yho = y[m_tr], y[m_va], y[m_ho]
    S["features"] = builder.describe()
    unmatched = [c for c in builder.feature_names_ if len(match_spec(c)) != 1]
    if unmatched:
        raise AssertionError(f"features without exactly one documented spec: {unmatched}")
    if not quick:
        # The full catalog includes counts and dropped columns computed from the competition
        # data, so it is written under reports/ (kept local) rather than over docs/.
        catalog_path = PROJECT_ROOT / "reports" / "feature_catalog.md"
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_text(render_catalog(builder.feature_names_, builder.dropped_))
    log.info(
        "features_ready",
        n_features=len(builder.feature_names_),
        train=len(Xtr),
        val=len(Xva),
        holdout=len(Xho),
    )

    # ------------------------------------------------------------- candidates
    rows, pipes, val_scores = [], {}, {}

    def run(cand: ModelConfig, stage: int):
        if cand.label in pipes:
            return
        log.info("fitting", model=cand.label, stage=stage)
        with mlflow.start_run(run_name=cand.label):
            pipe, s, row = _fit_eval(cand, builder, Xtr, ytr, Xva, yva, n_boot, seed)
            row["stage"] = stage
            mlflow.set_tags(
                {
                    "phase": "3",
                    "family": cand.family,
                    "strategy": cand.strategy,
                    "stage": stage,
                    "quick": quick,
                }
            )
            mlflow.log_params(
                {
                    "family": cand.family,
                    "strategy": cand.strategy,
                    **cand.params,
                    "n_features": len(builder.feature_names_),
                    "train_rows": len(Xtr),
                    "resample_ratio_if_any": 0.2,
                }
            )
            mlflow.log_metrics(
                {
                    k: float(v)
                    for k, v in row.items()
                    if k.startswith(("val_", "fit_", "infer_")) and v is not None
                }
            )
        rows.append(row)
        pipes[cand.label] = (cand, pipe)
        val_scores[cand.label] = s
        log.info(
            "fitted",
            model=cand.label,
            val_pr_auc=round(row["val_pr_auc"], 4),
            fit_s=round(row["fit_seconds"], 1),
        )

    for cand in STAGE1:
        run(cand, 1)
    stage1 = pd.DataFrame(rows)
    for fam, variants in STAGE2_PARAMS.items():
        best = stage1[stage1["family"] == fam].sort_values("val_pr_auc", ascending=False).iloc[0]
        for params in variants:
            run(ModelConfig(fam, best["strategy"], params), 2)
    val = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    val.to_csv(out / "candidates_validation.csv", index=False)

    # ------------------------------------------------- locked, pre-declared selection
    sup = val[val["family"] != "isolation_forest"]
    leader = sup.iloc[0]
    tied = sup[sup["val_pr_auc"] >= leader["val_pr_auc_ci_low"]]
    chosen = tied.sort_values("infer_ms_per_1k").iloc[0]
    selection = {
        "rule": "max validation PR-AUC; ties (>= leader's 95% CI lower bound) "
        "broken by lowest inference time",
        "leader": leader["label"],
        "leader_val_pr_auc": leader["val_pr_auc"],
        "leader_ci": [leader["val_pr_auc_ci_low"], leader["val_pr_auc_ci_high"]],
        "tied_candidates": tied["label"].tolist(),
        "selected": chosen["label"],
        "locked_utc": datetime.now(UTC).isoformat(),
        "holdout_scored_before_lock": False,
    }
    _dump(selection, out / "selection.json")
    sel_cfg, sel_pipe = pipes[chosen["label"]]
    log.info("selection_locked", selected=chosen["label"], tied=len(tied))

    # ----------------------------------------------------------- calibration (validation)
    s_va = val_scores[sel_cfg.label]
    half = len(s_va) // 2  # validation rows are in time order
    cal_cmp = compare_calibrators(s_va[:half], yva[:half], s_va[half:], yva[half:])
    order = ["none", "sigmoid", "isotonic"]
    cal_method = min(order, key=lambda m: (round(cal_cmp[m]["brier"], 8), order.index(m)))
    calibrator = ScoreCalibrator(cal_method).fit(s_va, yva)
    p_va = calibrator.transform(s_va)
    _dump(
        {"comparison_fit_first_half_eval_second_half": cal_cmp, "chosen": cal_method},
        out / "calibration.json",
    )

    # ------------------------------------------------------------- threshold (validation)
    sweep = threshold_sweep(yva, p_va, amount[m_va], costs=base_costs)
    sweep.to_csv(out / "threshold_sweep_validation.csv", index=False)
    thr = choose_threshold(sweep, cfg.selection.get("threshold_policy", "min_cost"))
    policies = {"min_cost": thr, "max_f1": choose_threshold(sweep, "max_f1")}
    try:
        policies["precision_floor_0.5"] = choose_threshold(sweep, "precision_floor", 0.5)
    except ValueError:
        policies["precision_floor_0.5"] = None
    save(eplots.fig_threshold(sweep, thr, base_costs.alert_cost), fig_dir / "model_threshold_validation.png")
    S["threshold"] = {
        "policy": cfg.selection.get("threshold_policy", "min_cost"),
        "value": thr,
        "alternatives_on_validation": policies,
    }

    # ------------------------------------------------------------- holdout (once)
    ho_scores = {lab: predict_score(p, c, Xho) for lab, (c, p) in pipes.items()}
    ho_rows = []
    for lab, s in ho_scores.items():
        rm = ranking_metrics(yho, s)
        ho_rows.append({"label": lab, "holdout_pr_auc": rm["pr_auc"], "holdout_roc_auc": rm["roc_auc"]})
    comp = val.merge(pd.DataFrame(ho_rows), on="label")
    comp.to_csv(out / "candidates_validation_and_holdout.csv", index=False)

    s_ho = ho_scores[sel_cfg.label]
    p_ho = calibrator.transform(s_ho)
    rm_raw = ranking_metrics(yho, s_ho)
    rm_cal = ranking_metrics(yho, p_ho)
    ci = bootstrap_ci(yho, s_ho, n_boot=n_boot, seed=seed)
    from sklearn.metrics import roc_auc_score

    ci_roc = bootstrap_ci(yho, s_ho, metric=roc_auc_score, n_boot=n_boot, seed=seed)
    tm = threshold_metrics(yho, p_ho, thr)
    cost = hypothetical_cost(yho, p_ho, amount[m_ho], thr, base_costs)
    t_infer0 = time.perf_counter()
    _ = calibrator.transform(predict_score(sel_pipe, sel_cfg, builder.transform(feats[m_ho])))
    e2e_ms = (time.perf_counter() - t_infer0) / m_ho.sum() * 1e6
    policy_rows = []
    for name, t in policies.items():
        if t is not None:
            policy_rows.append(
                {
                    "policy": name,
                    "threshold_from_validation": t,
                    **{
                        f"holdout_{k}": v
                        for k, v in threshold_metrics(yho, p_ho, t).items()
                        if k != "threshold"
                    },
                    **{
                        f"holdout_{k}": v
                        for k, v in hypothetical_cost(yho, p_ho, amount[m_ho], t, base_costs).items()
                    },
                }
            )
    pd.DataFrame(policy_rows).to_csv(out / "threshold_policies_holdout.csv", index=False)
    sens = []
    for c in ca.get("alert_cost_sensitivity", []):
        costs = CostAssumptions(alert_cost=float(c))
        t_c = choose_threshold(threshold_sweep(yva, p_va, amount[m_va], costs=costs), "min_cost")
        sens.append(
            {
                "alert_cost": c,
                "threshold_from_validation": t_c,
                **{
                    f"holdout_{k}": v
                    for k, v in threshold_metrics(yho, p_ho, t_c).items()
                    if k != "threshold"
                },
                **{
                    f"holdout_{k}": v
                    for k, v in hypothetical_cost(yho, p_ho, amount[m_ho], t_c, costs).items()
                },
            }
        )
    pd.DataFrame(sens).to_csv(out / "cost_sensitivity_holdout.csv", index=False)
    cal_ho = {
        m: probability_metrics(yho, ScoreCalibrator(m).fit(s_va, yva).transform(s_ho))
        for m in ("none", "sigmoid", "isotonic")
    }
    rel = {
        m: reliability_table(yho, ScoreCalibrator(m).fit(s_va, yva).transform(s_ho))
        for m in ("none", "sigmoid", "isotonic")
    }
    save(eplots.fig_reliability(rel), fig_dir / "model_calibration_holdout.png")
    S["holdout_selected"] = {
        "model": sel_cfg.label,
        "pr_auc": rm_raw["pr_auc"],
        "pr_auc_ci95": ci,
        "roc_auc": rm_raw["roc_auc"],
        "roc_auc_ci95": ci_roc,
        "pr_auc_after_calibration": rm_cal["pr_auc"],
        "base_rate": rm_raw["base_rate"],
        "n": rm_raw["n"],
        "calibration_method": cal_method,
        "probability_metrics_by_method": cal_ho,
        "at_threshold": tm,
        "hypothetical_cost": cost,
        "end_to_end_ms_per_1k_rows": e2e_ms,
    }

    # best per family PR curves (holdout)
    best_fam = comp[comp["label"].isin(sup["label"]) | (comp["family"] == "isolation_forest")]
    fam_best = best_fam.sort_values("val_pr_auc", ascending=False).groupby("family").head(1)
    curves = {f"{r.family} ({r.strategy})": ho_scores[r.label] for r in fam_best.itertuples()}
    save(
        eplots.fig_pr_curves(yho, curves, "Precision–recall on the holdout window", float(yho.mean())),
        fig_dir / "model_pr_curves_holdout.png",
    )
    save(eplots.fig_model_comparison(val, sel_cfg.label), fig_dir / "model_comparison_validation.png")

    # ------------------------------------------------------------------- segments
    anchor = d1_anchor(feats)
    uid = entity_key(feats.assign(D1_anchor=anchor), ["card1", "addr1", "D1_anchor"])
    seen = set(uid[m_tr | m_va].dropna())
    uid_ho = uid[m_ho]
    seg_def = {
        "all": np.ones(m_ho.sum(), bool),
        "ProductCD=W": (feats.loc[m_ho, "ProductCD"] == "W").to_numpy(),
        "ProductCD!=W": (feats.loc[m_ho, "ProductCD"] != "W").to_numpy(),
        "has_identity=1": (feats.loc[m_ho, "has_identity"] == 1).to_numpy(),
        "has_identity=0": (feats.loc[m_ho, "has_identity"] == 0).to_numpy(),
        "proxy customer seen before holdout": (uid_ho.notna() & uid_ho.isin(seen)).to_numpy(),
        "proxy customer NOT seen before": (uid_ho.notna() & ~uid_ho.isin(seen)).to_numpy(),
        "no proxy key (incomplete)": uid_ho.isna().to_numpy(),
    }
    segs = []
    for name, mask in seg_def.items():
        yy, ss, pp = yho[mask], s_ho[mask], p_ho[mask]
        row = {
            "segment": name,
            "rows": int(mask.sum()),
            "fraud": int(yy.sum()),
            "fraud_rate": float(yy.mean()),
        }
        if 0 < yy.sum() < len(yy):
            row |= {
                "pr_auc": ranking_metrics(yy, ss)["pr_auc"],
                "roc_auc": ranking_metrics(yy, ss)["roc_auc"],
            }
            lo, hi = bootstrap_ci(yy, ss, n_boot=n_boot, seed=seed)
            row |= {"pr_auc_ci_low": lo, "pr_auc_ci_high": hi}
        row |= {
            k: v
            for k, v in threshold_metrics(yy, pp, thr).items()
            if k in ("precision", "recall", "fpr", "alert_rate")
        }
        segs.append(row)
    pd.DataFrame(segs).to_csv(out / "segments_holdout.csv", index=False)

    # ----------------------------------------------------- stability (rolling origin)
    stab = []
    idx_tr = np.flatnonzero(m_tr)
    n_tr = len(idx_tr)
    fixed = dict(sel_cfg.params)
    if sel_cfg.family == "xgboost":
        fixed |= {"n_estimators": int(chosen["best_iteration"]) + 1, "early_stopping_rounds": None}
    for k, cut in enumerate((0.55, 0.70, 0.85)):
        a, b = idx_tr[: int(cut * n_tr)], idx_tr[int(cut * n_tr) : int((cut + 0.15) * n_tr)]
        fb = FeatureBuilder(random_state=seed).fit(feats.iloc[a])
        fcfg = ModelConfig(sel_cfg.family, sel_cfg.strategy, fixed, label=f"fold{k}")
        fp = build_pipeline(fcfg, fb, y[a], seed=seed)
        fit_pipeline(fp, fcfg, fb.transform(feats.iloc[a]), y[a])
        fs = predict_score(fp, fcfg, fb.transform(feats.iloc[b]))
        stab.append(
            {
                "fold": k,
                "train_rows": len(a),
                "eval_rows": len(b),
                "eval_fraud": int(y[b].sum()),
                **{
                    f"eval_{kk}": v
                    for kk, v in ranking_metrics(y[b], fs).items()
                    if kk in ("pr_auc", "roc_auc")
                },
            }
        )
    stab_df = pd.DataFrame(stab)
    stab_df.to_csv(out / "stability_rolling_origin.csv", index=False)

    # ---------------------------------------------------------------- 30-day gap
    gap_rows = [
        {
            "experiment": "A. train-window model, holdout, full history (baseline)",
            "holdout_pr_auc": rm_raw["pr_auc"],
            "holdout_roc_auc": rm_raw["roc_auc"],
        }
    ]
    keep = m_tr | m_ho  # remove the validation period from history: a ~32-day hole before holdout
    feats_gap = build_feature_frame(feats.loc[keep, raw_cols].reset_index(drop=True))
    ho_gap = (window[keep] == "holdout").to_numpy()
    s_gap = predict_score(sel_pipe, sel_cfg, builder.transform(feats_gap[ho_gap]))
    rmg = ranking_metrics(y[keep][ho_gap], s_gap)
    gap_rows.append(
        {
            "experiment": "B. same model, holdout history WITHOUT the preceding validation period "
            "(simulates the Kaggle 30-day gap)",
            "holdout_pr_auc": rmg["pr_auc"],
            "holdout_roc_auc": rmg["roc_auc"],
        }
    )
    del feats_gap
    m_trva = m_tr | m_va
    rb = FeatureBuilder(random_state=seed).fit(feats[m_trva])
    rcfg = ModelConfig(sel_cfg.family, sel_cfg.strategy, fixed, label="refit_train_plus_validation")
    rp = build_pipeline(rcfg, rb, y[m_trva], seed=seed)
    fit_pipeline(rp, rcfg, rb.transform(feats[m_trva]), y[m_trva])
    rs = predict_score(rp, rcfg, rb.transform(feats[m_ho]))
    rmr = ranking_metrics(yho, rs)
    gap_rows.append(
        {
            "experiment": "C. same configuration refit on train+validation (fresher model, no gap)",
            "holdout_pr_auc": rmr["pr_auc"],
            "holdout_roc_auc": rmr["roc_auc"],
        }
    )
    gap_rows.append(
        {
            "experiment": "reference: selected model on validation (days right after training)",
            "holdout_pr_auc": float(chosen["val_pr_auc"]),
            "holdout_roc_auc": float(chosen["val_roc_auc"]),
        }
    )
    pd.DataFrame(gap_rows).to_csv(out / "gap_experiment.csv", index=False)

    # ---------------------------------------------------------- feature importance
    xgb_label = (
        sel_cfg.label if sel_cfg.family == "xgboost" else sup[sup["family"] == "xgboost"].iloc[0]["label"]
    )
    booster = pipes[xgb_label][1].named_steps["clf"].get_booster()
    gain = pd.Series(booster.get_score(importance_type="gain"))
    total_gain = pd.Series(booster.get_score(importance_type="total_gain"))
    imp = pd.DataFrame(
        {
            "feature": total_gain.index,
            "total_gain": total_gain.values,
            "mean_gain": gain.reindex(total_gain.index).values,
        }
    )
    imp["share"] = imp["total_gain"] / imp["total_gain"].sum()
    imp["spec"] = [match_spec(f)[0].name for f in imp["feature"]]
    imp = imp.sort_values("total_gain", ascending=False).reset_index(drop=True)
    imp.to_csv(out / "feature_importance_xgboost.csv", index=False)
    fam_imp = imp.groupby("spec")["share"].sum().sort_values(ascending=False).reset_index()
    save(eplots.fig_importance(imp, fam_imp), fig_dir / "model_feature_importance.png")
    lr_label = sup[sup["family"] == "logreg"].iloc[0]["label"]
    lr_pipe = pipes[lr_label][1]
    coef = pd.DataFrame(
        {
            "feature": lr_pipe.named_steps["prep"].get_feature_names_out(),
            "coef": lr_pipe.named_steps["clf"].coef_.ravel(),
        }
    )
    coef.reindex(coef["coef"].abs().sort_values(ascending=False).index).to_csv(
        out / "logreg_coefficients.csv", index=False
    )

    # ------------------------------------------------------------------- persist
    version = f"fraudlens-{sel_cfg.family}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    S["model_version"] = version
    S["selection"] = selection
    S["stability"] = {
        "pr_auc_mean": float(stab_df["eval_pr_auc"].mean()),
        "pr_auc_sd": float(stab_df["eval_pr_auc"].std(ddof=1)),
    }
    S["runtime_minutes"] = (time.time() - t_start) / 60
    if not quick:
        mdir = settings.models_dir / version
        mdir.mkdir(parents=True, exist_ok=True)
        joblib.dump(builder, mdir / "feature_builder.joblib")
        joblib.dump(sel_pipe, mdir / "model_pipeline.joblib")
        joblib.dump(calibrator, mdir / "calibrator.joblib")
        _dump(
            {
                "threshold": thr,
                "policy": S["threshold"]["policy"],
                "applies_to": "calibrated probability",
                "cost_assumptions": {
                    "alert_cost": base_costs.alert_cost,
                    "missed_fraud_cost": base_costs.missed_fraud_cost,
                    "status": "HYPOTHETICAL",
                },
            },
            mdir / "threshold.json",
        )
        _dump(
            [
                {"feature": f, **{k: v for k, v in asdict(match_spec(f)[0]).items() if k != "pattern"}}
                for f in builder.feature_names_
            ],
            mdir / "feature_definitions.json",
        )
        sample = np.flatnonzero(m_ho)[:: max(1, m_ho.sum() // 2000)][:2000]
        feats.iloc[sample].to_parquet(mdir / "reproducibility_sample_inputs.parquet")
        pd.DataFrame(
            {
                schema.ID_COL: feats[schema.ID_COL].iloc[sample].to_numpy(),
                "calibrated_probability": calibrator.transform(
                    predict_score(sel_pipe, sel_cfg, builder.transform(feats.iloc[sample]))
                ),
            }
        ).to_parquet(mdir / "reproducibility_sample_scores.parquet")
        meta = {
            "model_version": version,
            "package_version": __version__,
            "created_utc": datetime.now(UTC).isoformat(),
            "model": {
                "family": sel_cfg.family,
                "strategy": sel_cfg.strategy,
                "params": sel_cfg.params,
                "best_iteration": chosen.get("best_iteration"),
            },
            "data": {
                "source": "IEEE-CIS train_transaction.csv + train_identity.csv (Kaggle)",
                "windows": S["windows"],
            },
            "features": S["features"],
            "calibration": cal_method,
            "threshold": thr,
            "validation": {
                k: chosen[k] for k in ("val_pr_auc", "val_pr_auc_ci_low", "val_pr_auc_ci_high", "val_roc_auc")
            },
            "holdout": S["holdout_selected"],
            "selection": selection,
            "intended_use": "rank transactions for human review; not for automatic declines",
        }
        _dump(meta, mdir / "metadata.json")
        comp.to_csv(mdir / "experiment_results.csv", index=False)
        S["model_dir"] = project_relative(mdir)

    _dump(S, out / "summary.json")
    from fraud_detection.models import report

    S["report"] = project_relative(report.main(quick))
    with mlflow.start_run(run_name=f"SELECTED::{sel_cfg.label}"):
        mlflow.set_tags({"phase": "3", "selected": "true", "quick": quick, "model_version": version})
        mlflow.log_params(
            {
                "family": sel_cfg.family,
                "strategy": sel_cfg.strategy,
                **sel_cfg.params,
                "calibration": cal_method,
                "threshold": thr,
                "n_features": len(builder.feature_names_),
            }
        )
        mlflow.log_metrics(
            {
                "holdout_pr_auc": rm_raw["pr_auc"],
                "holdout_roc_auc": rm_raw["roc_auc"],
                "holdout_precision": tm["precision"],
                "holdout_recall": tm["recall"],
                "holdout_f1": tm["f1"],
                "holdout_fpr": tm["fpr"],
                "holdout_fnr": tm["fnr"],
                "val_pr_auc": float(chosen["val_pr_auc"]),
            }
        )
        mlflow.log_artifacts(str(out), artifact_path="reports")
        mlflow.log_text("\n".join(builder.feature_names_), "features.txt")
        if not quick:
            mlflow.log_artifacts(str(mdir), artifact_path="model")
    log.info("experiment_complete", minutes=round(S["runtime_minutes"], 1), selected=sel_cfg.label)
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FraudLens Phase 3 experiment")
    ap.add_argument("--quick", action="store_true", help="smoke test on a 1/8 row subsample; no model saved")
    main(quick=ap.parse_args().quick)
