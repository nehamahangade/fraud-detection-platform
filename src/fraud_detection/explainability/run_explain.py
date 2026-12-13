"""Phase 4: SHAP explanations of the persisted model on the untouched holdout window.

    python -m fraud_detection.explainability.run_explain [--version <model_version>] [--sample 20000]

Steps
1. Load the persisted bundle and rebuild the holdout feature rows exactly as in training
   (same history features over the labelled timeline, same fitted FeatureBuilder).
2. Check that the rebuilt rows reproduce the stored holdout PR-AUC, so explanations describe
   the model that was evaluated.
3. Exact TreeSHAP (XGBoost ``pred_contribs`` on the trees the model uses); check additivity
   against the model's own margin and cross-check against the ``shap`` package.
4. Global and family importance, missingness attribution, correlated-feature groups,
   summary and dependence plots, and four rule-selected transaction case studies.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from fraud_detection.analysis.plots import save
from fraud_detection.config import get_settings
from fraud_detection.data import schema
from fraud_detection.evaluation.metrics import ranking_metrics
from fraud_detection.explainability import plots as xplots
from fraud_detection.explainability.explain import (
    _pct,
    describe_feature,
    explain_text,
    global_family_importance,
    global_importance,
    missingness_share,
    reason_codes,
    tree_shap,
)
from fraud_detection.explainability.labels import feature_label, label_map, reason_label
from fraud_detection.features.engineering import build_feature_frame
from fraud_detection.logging_utils import get_logger
from fraud_detection.models.registry import load_bundle

log = get_logger(__name__)


def _holdout_frame(settings) -> tuple[pd.DataFrame, np.ndarray]:
    raw = pd.read_parquet(settings.interim_dir / "train_merged.parquet")
    raw = raw.sort_values([schema.TIME_COL, schema.ID_COL], kind="mergesort").reset_index(drop=True)
    feats = build_feature_frame(raw)  # history over the whole labelled timeline, as in training
    del raw
    manifest = pd.read_parquet(settings.processed_dir / "split_manifest.parquet")
    if not np.array_equal(manifest[schema.ID_COL].to_numpy(), feats[schema.ID_COL].to_numpy()):
        raise AssertionError("split manifest does not match the rebuilt feature frame row order")
    ho = (manifest["window"] == "holdout").to_numpy()
    fh = feats[ho].reset_index(drop=True)
    return fh, fh[schema.TARGET_COL].to_numpy().astype(int)


def _shap_package_crosscheck(pipeline, X: pd.DataFrame, ours: pd.DataFrame) -> dict:
    """Independent check with the shap package on a small sample. Reported, not assumed."""
    try:
        import shap

        clf = pipeline.steps[-1][1]
        best = getattr(clf, "best_iteration", None)
        booster = clf.get_booster()
        if best is not None:
            booster = booster[: int(best) + 1]
        sv = shap.TreeExplainer(booster).shap_values(X)
        diff = float(np.abs(np.asarray(sv) - ours.to_numpy()).max())
        return {"ok": diff < 1e-3, "max_abs_diff": diff, "rows": len(X), "shap_version": shap.__version__}
    except Exception as e:  # recorded in the report rather than hidden
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _cases(prob: np.ndarray, y: np.ndarray, amount: np.ndarray, thr: float) -> dict[str, int]:
    """Deterministic, rule-based case selection (no hand-picking)."""
    idx = np.arange(len(prob))
    out = {}
    tp = idx[(y == 1) & (prob >= thr)]
    fp = idx[(y == 0) & (prob >= thr)]
    fn = idx[(y == 1) & (prob < thr)]
    flagged = idx[prob >= thr]
    if len(tp):
        out["high_confidence_alert_confirmed_fraud"] = int(tp[np.argmax(prob[tp])])
    if len(fp):
        out["false_alarm_highest_score_legitimate"] = int(fp[np.argmax(prob[fp])])
    if len(fn):
        out["missed_fraud_largest_amount"] = int(fn[np.argmax(amount[fn])])
    if len(flagged):
        out["borderline_alert_closest_above_threshold"] = int(flagged[np.argmin(prob[flagged] - thr)])
    return out


_CASE_TITLES = {
    "high_confidence_alert_confirmed_fraud": "Case A: high-score alert (label: fraud)",
    "false_alarm_highest_score_legitimate": "Case B: false alarm, highest-scoring legitimate transaction",
    "missed_fraud_largest_amount": "Case C: missed fraud, largest amount below the threshold",
    "borderline_alert_closest_above_threshold": "Case D: borderline alert, closest above the threshold",
}


def main(version: str | None = None, sample: int = 20_000, seed: int = 42) -> dict:
    t0 = time.time()
    settings = get_settings()
    out = settings.reports_dir / "explainability"
    figs = settings.reports_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(version)
    S: dict = {"model_version": bundle.version, "generated_utc": datetime.now(UTC).isoformat()}
    if bundle.config.family != "xgboost":
        raise SystemExit(f"run_explain supports the XGBoost family; selected model is {bundle.config.family}")

    fh, y = _holdout_frame(settings)
    Xh = bundle.transform(fh)
    raw_score = bundle.raw_score(Xh)
    prob = bundle.calibrator.transform(raw_score)
    rm = ranking_metrics(y, raw_score)
    stored = bundle.metadata["holdout"]["pr_auc"]
    S["reproduction"] = {
        "holdout_pr_auc_rebuilt": rm["pr_auc"],
        "holdout_pr_auc_stored": stored,
        "abs_diff": abs(rm["pr_auc"] - stored),
        "rows": len(y),
    }
    if abs(rm["pr_auc"] - stored) > 1e-6:
        raise AssertionError(f"rebuilt holdout does not reproduce the stored PR-AUC: {S['reproduction']}")
    log.info("holdout_reproduced", pr_auc=round(rm["pr_auc"], 5))

    rng = np.random.default_rng(seed)
    sidx = np.sort(rng.choice(len(Xh), min(sample, len(Xh)), replace=False))
    Xs = Xh.iloc[sidx]
    t1 = time.perf_counter()
    ex = tree_shap(bundle.pipeline, Xs)
    S["shap_seconds_per_1k_rows"] = (time.perf_counter() - t1) / len(Xs) * 1000
    S["additivity_max_error"] = ex.check_additivity()
    p_from_margin = 1 / (1 + np.exp(-ex.margin))
    S["margin_matches_model_max_abs_diff"] = float(np.abs(p_from_margin - raw_score[sidx]).max())
    if S["margin_matches_model_max_abs_diff"] > 1e-4:
        raise AssertionError("explained margin does not match the model's predict_proba")
    S["shap_package_crosscheck"] = _shap_package_crosscheck(
        bundle.pipeline, Xs.iloc[:300], ex.values.iloc[:300]
    )
    S["sample"] = {
        "rows": len(Xs),
        "fraud": int(y[sidx].sum()),
        "seed": seed,
        "note": "uniform random sample of the holdout window",
    }

    imp = global_importance(ex.values)
    fam = global_family_importance(ex.values)
    miss = missingness_share(ex.values, Xs)
    imp = imp.merge(miss, on="feature")
    imp["description"] = [describe_feature(f) for f in imp["feature"]]
    imp["label"] = [feature_label(f) for f in imp["feature"]]
    imp.to_csv(out / "global_importance.csv", index=False)
    fam.to_csv(out / "family_importance.csv", index=False)

    top20 = imp["feature"].head(20).tolist()
    rho = Xs[top20].rank().corr()
    pairs = [
        (a, b, float(rho.loc[a, b]))
        for i, a in enumerate(top20)
        for b in top20[i + 1 :]
        if abs(rho.loc[a, b]) >= 0.8
    ]
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman"]).to_csv(
        out / "top20_correlated_pairs.csv", index=False
    )
    total_abs = ex.values.abs().to_numpy().sum()
    miss_abs = ex.values.abs().where(Xs.isna(), 0).to_numpy().sum()
    S["share_of_attribution_on_missing_values"] = float(miss_abs / total_abs)
    S["top20_correlated_pairs"] = len(pairs)

    shown = label_map(imp["feature"])  # display labels only; every computation uses the column names
    save(xplots.fig_global_importance(imp, fam, labels=shown), figs / "shap_global_importance.png")
    save(
        xplots.fig_beeswarm(
            ex.values, Xs, top20, seed=seed, coded=set(bundle.builder.code_columns_), labels=shown
        ),
        figs / "shap_summary_beeswarm.png",
    )
    dep = [f for f in imp["feature"] if f not in bundle.builder.code_columns_][:6]
    log_x = {f for f in dep if f in ("TransactionAmt",) or "secs_since_prev" in f or "amt_ratio" in f}
    save(
        xplots.fig_dependence(ex.values, Xs, dep, shown, seed=seed, log_x=log_x),
        figs / "shap_dependence.png",
    )
    S["dependence_features"] = dep

    amount = fh[schema.AMOUNT_COL].to_numpy(dtype=float)
    cases = _cases(prob, y, amount, bundle.threshold)
    case_out = []
    if cases:
        cidx = list(cases.values())
        cex = tree_shap(bundle.pipeline, Xh.iloc[cidx])
        cex.check_additivity()
        for k, (name, i) in enumerate(cases.items()):
            codes = reason_codes(cex.values.iloc[k], Xh.iloc[i], fh.iloc[i], top_k=6)
            rest = float(cex.margin[k] - cex.base[k] - sum(c["shap_log_odds"] for c in codes))
            text = explain_text(codes, float(prob[i]), bundle.threshold, rest=rest)
            rec = {
                "case": name,
                "title": _CASE_TITLES[name],
                "transaction_id": int(fh[schema.ID_COL].iloc[i]),
                "label_isFraud": int(y[i]),
                "probability": float(prob[i]),
                "threshold": bundle.threshold,
                "amount": float(amount[i]),
                "product": str(fh["ProductCD"].iloc[i]),
                "base_log_odds": float(cex.base[k]),
                "margin_log_odds": float(cex.margin[k]),
                "reasons": codes,
                "narrative": text,
            }
            case_out.append(rec)
            save(
                xplots.fig_waterfall(
                    pd.DataFrame([{**c, "description": reason_label(c["feature"])} for c in codes]),
                    float(cex.base[k]),
                    float(cex.margin[k]),
                    rec["title"],
                    f"TransactionID {rec['transaction_id']} · probability {_pct(rec['probability'])} "
                    f"· threshold {bundle.threshold:.1%} · historical label isFraud={rec['label_isFraud']}",
                ),
                figs / f"shap_case_{chr(65 + k)}.png",
            )
    (out / "cases.json").write_text(json.dumps(case_out, indent=2))
    S["cases"] = {c["case"]: c["transaction_id"] for c in case_out}
    S["runtime_minutes"] = (time.time() - t0) / 60
    (out / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    (settings.reports_dir / "explainability_report.md").write_text(
        render_report(S, imp, fam, pairs, case_out)
    )
    log.info("explainability_complete", minutes=round(S["runtime_minutes"], 1))
    return S


def render_report(S: dict, imp: pd.DataFrame, fam: pd.DataFrame, pairs: list, cases: list[dict]) -> str:
    cc = S["shap_package_crosscheck"]
    lines = [
        "# FraudLens: explainability report (generated)",
        "",
        f"Model `{S['model_version']}`, generated by `python -m fraud_detection.explainability.run_explain`.",
        "How to read it: [docs/explainability.md](../docs/explainability.md).",
        "",
        "## Integrity checks",
        "",
        f"- Holdout rebuilt from raw data reproduces the stored PR-AUC: {S['reproduction']['holdout_pr_auc_rebuilt']:.5f} "
        f"vs {S['reproduction']['holdout_pr_auc_stored']:.5f} ({S['reproduction']['rows']:,} rows).",
        f"- SHAP additivity (base + contributions = model margin): max error {S['additivity_max_error']:.2e}.",
        f"- Explained margin vs the model's predict_proba: max |Δp| {S['margin_matches_model_max_abs_diff']:.2e}.",
        "- Cross-check with the `shap` package: "
        + (
            f"max |Δ| {cc['max_abs_diff']:.2e} on {cc['rows']} rows (shap {cc['shap_version']})."
            if "max_abs_diff" in cc
            else f"not completed ({cc.get('error')}); native TreeSHAP used, additivity verified."
        ),
        f"- Sample: {S['sample']['rows']:,} holdout rows ({S['sample']['fraud']:,} fraud), uniform random, seed {S['sample']['seed']}.",
        f"- Cost: {S['shap_seconds_per_1k_rows']:.2f} s per 1,000 rows explained.",
        "",
        "## Global importance (mean |SHAP|, top 25)",
        "",
        imp.head(25)[
            [
                "feature",
                "label",
                "family",
                "mean_abs_shap",
                "share",
                "missing_rate",
                "abs_shap_when_missing",
                "description",
            ]
        ]
        .round(4)
        .to_markdown(index=False),
        "",
        "## By feature family",
        "",
        fam.round(4).to_markdown(index=False),
        "",
        f"Share of all attribution that falls on **missing** values: {S['share_of_attribution_on_missing_values']:.1%}.",
        "",
        f"## Correlated inputs among the top 20 (|Spearman| ≥ 0.8): {len(pairs)} pairs",
        "",
        (
            pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman"])
            .round(3)
            .to_markdown(index=False)
            if pairs
            else "None."
        ),
        "",
        "Credit between correlated inputs is split by the trees, not by meaning. Read these together.",
        "",
        "## Figures",
        "",
        "![global](figures/shap_global_importance.png)",
        "![beeswarm](figures/shap_summary_beeswarm.png)",
        "![dependence](figures/shap_dependence.png)",
        "",
        "## Case studies (selected by fixed rules, not by hand)",
        "",
    ]
    for k, c in enumerate(cases):
        lines += [
            f"### {c['title']}",
            "",
            f"TransactionID {c['transaction_id']} · amount {c['amount']:,.2f} · product {c['product']} · "
            f"historical label isFraud={c['label_isFraud']}",
            "",
            "```text",
            c["narrative"],
            "```",
            "",
            f"![case](figures/shap_case_{chr(65 + k)}.png)",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FraudLens Phase 4 explainability")
    ap.add_argument("--version", default=None)
    ap.add_argument("--sample", type=int, default=20_000)
    a = ap.parse_args()
    main(a.version, a.sample)
