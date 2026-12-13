"""Render reports/model_report.md from the files the experiment wrote (no recomputation).

    python -m fraud_detection.models.report [--quick]

Every number in the report is read from reports/model[_quick]/*.csv|json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fraud_detection.config import get_config, get_settings


def _t(df: pd.DataFrame, cols: list[str] | None = None, digits: int = 4) -> str:
    d = df[cols] if cols else df
    return d.round(digits).to_markdown(index=False)


_REASON = {
    "|r|": "near-duplicate V column (|r| ≥ 0.95)",
    "top": "near-constant",
    "missing": "almost always missing",
}


def _reasons(d: dict) -> str:
    return "; ".join(f"{_REASON.get(k, k)}: {v}" for k, v in d.items())


def render(out: Path) -> str:
    S = json.loads((out / "summary.json").read_text())
    sel = json.loads((out / "selection.json").read_text())
    cal = json.loads((out / "calibration.json").read_text())
    comp = pd.read_csv(out / "candidates_validation_and_holdout.csv")
    seg = pd.read_csv(out / "segments_holdout.csv")
    pol = pd.read_csv(out / "threshold_policies_holdout.csv")
    sens = pd.read_csv(out / "cost_sensitivity_holdout.csv")
    stab = pd.read_csv(out / "stability_rolling_origin.csv")
    gap = pd.read_csv(out / "gap_experiment.csv")
    imp = pd.read_csv(out / "feature_importance_xgboost.csv")
    h = S["holdout_selected"]
    at = h["at_threshold"]
    cost = h["hypothetical_cost"]
    w = S["windows"]
    fig = "figures/"  # both report locations sit next to their figures/ folder
    alert_cost = get_config().evaluation.cost_assumptions["alert_cost"]

    lines = [
        "# FraudLens: Phase 3 model report (generated)",
        "",
        f"Generated from `{out.name}/` by `python -m fraud_detection.models.report`. Every number below",
        "comes from the run's result files.",
        "",
    ]
    if S["quick"]:
        lines += ["> **SMOKE TEST on a 1/8 row sample. These numbers are not results.**", ""]
    lines += [
        "## Data windows (chronological, labelled training file only)",
        "",
        _t(
            pd.DataFrame(w)
            .T.reset_index(names="window")
            .assign(
                fraud_rate=lambda d: d["fraud"] / d["rows"],
                days=lambda d: (d["dt_max"] - d["dt_min"]) / 86400,
            )
        ),
        "",
        f"Features: {S['features']['n_features']} model inputs, fitted on {S['features']['n_fit_rows']:,} "
        f"training rows; {S['features']['n_dropped']} candidate columns dropped "
        f"({_reasons(S['features']['dropped_by_reason'])}).",
        "",
        "## Candidates (validation selects; holdout reported after the lock)",
        "",
        _t(
            comp,
            [
                "label",
                "stage",
                "val_pr_auc",
                "val_pr_auc_ci_low",
                "val_pr_auc_ci_high",
                "val_roc_auc",
                "holdout_pr_auc",
                "holdout_roc_auc",
                "fit_seconds",
                "infer_ms_per_1k",
            ],
        ),
        "",
        'Isolation Forest is unsupervised. Its "PR-AUC" ranks by anomaly score and is shown for comparison only.',
        "",
        "## Selection (locked before the holdout was scored)",
        "",
        f"- Rule: {sel['rule']}.",
        f"- Leader: `{sel['leader']}`, validation PR-AUC {sel['leader_val_pr_auc']:.4f} "
        f"(95 % CI {sel['leader_ci'][0]:.4f}–{sel['leader_ci'][1]:.4f}).",
        f"- Tied candidates: {', '.join(f'`{x}`' for x in sel['tied_candidates'])}.",
        f"- **Selected: `{sel['selected']}`**, locked at {sel['locked_utc']}.",
        "",
        "## Selected model on the holdout window",
        "",
        "| metric | value |",
        "|---|---|",
        f"| PR-AUC (average precision) | {h['pr_auc']:.4f} (95 % CI {h['pr_auc_ci95'][0]:.4f}–{h['pr_auc_ci95'][1]:.4f}) |",
        f"| ROC-AUC | {h['roc_auc']:.4f} (95 % CI {h['roc_auc_ci95'][0]:.4f}–{h['roc_auc_ci95'][1]:.4f}) |",
        f"| Base rate | {h['base_rate']:.4f} ({h['n']:,} rows) |",
        f"| Calibration | {h['calibration_method']} (chosen on validation by Brier) |",
        f"| Threshold (calibrated probability) | {at['threshold']:.4f} ({S['threshold']['policy']}, chosen on validation) |",
        f"| Confusion matrix | TP {at['tp']:,} · FP {at['fp']:,} · FN {at['fn']:,} · TN {at['tn']:,} |",
        f"| Precision / recall / F1 | {at['precision']:.4f} / {at['recall']:.4f} / {at['f1']:.4f} |",
        f"| FPR / FNR | {at['fpr']:.4f} / {at['fnr']:.4f} |",
        f"| Alert rate | {at['alert_rate']:.4f} |",
        f"| Inference, end to end | {h['end_to_end_ms_per_1k_rows']:.1f} ms per 1,000 rows (feature transform + model + calibration) |",
        "",
        "### Hypothetical cost (assumptions, not business figures)",
        "",
        f"Alert cost ${alert_cost:g} per alert (assumed); a missed fraud costs its "
        "transaction amount (assumed). Reference = flag nothing.",
        "",
        f"- Alert cost total {cost['alert_cost_total']:,.0f}; missed fraud amount {cost['missed_fraud_amount']:,.0f}; "
        f"total {cost['total_cost']:,.0f} vs flag-nothing {cost['reference_flag_nothing']:,.0f} "
        f"(index {cost['cost_index_vs_flag_nothing']:.3f}).",
        "- **These are not savings.** They compare thresholds under stated assumptions only.",
        "",
        "### Threshold policies (each chosen on validation, applied to holdout)",
        "",
        _t(
            pol,
            [
                "policy",
                "threshold_from_validation",
                "holdout_precision",
                "holdout_recall",
                "holdout_f1",
                "holdout_fpr",
                "holdout_alert_rate",
                "holdout_cost_index_vs_flag_nothing",
            ],
        ),
        "",
        "### Sensitivity to the assumed alert cost",
        "",
        _t(
            sens,
            [
                "alert_cost",
                "threshold_from_validation",
                "holdout_precision",
                "holdout_recall",
                "holdout_alert_rate",
                "holdout_cost_index_vs_flag_nothing",
            ],
        ),
        "",
        "## Calibration",
        "",
        "Compared on validation (fit on the first half, evaluated on the second):",
        "",
        _t(
            pd.DataFrame(cal["comparison_fit_first_half_eval_second_half"]).T.reset_index(names="method"),
            digits=5,
        ),
        "",
        "On the holdout (each fit on all of validation):",
        "",
        _t(pd.DataFrame(h["probability_metrics_by_method"]).T.reset_index(names="method"), digits=5),
        "",
        "## Segments (holdout, selected model, same threshold)",
        "",
        _t(seg),
        "",
        "## Stability: rolling origin inside the training window",
        "",
        _t(stab),
        "",
        f"Mean PR-AUC {S['stability']['pr_auc_mean']:.4f}, SD {S['stability']['pr_auc_sd']:.4f}.",
        "",
        "## Gap experiment (Kaggle test starts 30 days after training ends)",
        "",
        _t(gap),
        "",
        "## Feature importance (XGBoost total gain, top 25)",
        "",
        _t(imp.head(25), ["feature", "spec", "share"]),
        "",
        "## Figures",
        "",
    ]
    for f in (
        "model_comparison_validation",
        "model_pr_curves_holdout",
        "model_threshold_validation",
        "model_calibration_holdout",
        "model_feature_importance",
    ):
        lines.append(f"![{f}]({fig}{f}.png)")
    lines.append("")
    return "\n".join(lines)


def main(quick: bool = False) -> Path:
    s = get_settings()
    out = s.reports_dir / ("model_quick" if quick else "model")
    dest = out / "model_report.md" if quick else s.reports_dir / "model_report.md"
    dest.write_text(render(out))
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    print(main(ap.parse_args().quick))
