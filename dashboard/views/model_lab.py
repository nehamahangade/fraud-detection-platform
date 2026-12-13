"""Model Lab: how the model was chosen and how well it does, from saved experiment outputs.

Validation (used for selection, calibration and the threshold) and the untouched holdout
(scored once, after the choice was locked) are always shown apart. Curves are recomputed from
the batch scores of the persisted model, which reproduce the stored holdout metrics exactly.
"""

from __future__ import annotations

import re

import backend as be
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from sklearn.metrics import precision_recall_curve, roc_curve
from views import components as cp

from fraud_detection.evaluation.metrics import ranking_metrics, reliability_table, threshold_metrics
from fraud_detection.explainability.explain import explain_text
from fraud_detection.explainability.labels import anonymized_note, feature_label

P = "ml_"
CFG = {"displayModeBar": False}
WIN_COLORS = {"validation": ui.SERIES[0], "holdout": ui.SERIES[1]}


@st.cache_data(ttl=3600, show_spinner=False)
def _curves(window: str) -> dict | None:
    s = be.snapshot(window, ("probability", "isFraud"))
    if s is None:
        return None
    y, p = s["isFraud"].to_numpy().astype(int), s["probability"].to_numpy()
    prec, rec, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    step = max(1, len(prec) // 1500)  # thin the curves for drawing; metrics use every point
    rstep = max(1, len(fpr) // 1500)
    return {
        "pr": (rec[::step], prec[::step]),
        "roc": (fpr[::rstep], tpr[::rstep]),
        "rank": ranking_metrics(y, p),
        "y": y,
        "p": p,
    }


def _dossier(ctx) -> None:
    m = ctx.bundle.metadata
    sel = be.report_json("model/selection.json") or {}
    clf = ctx.bundle.pipeline.steps[-1][1]
    hp = clf.get_params()
    best = m["model"].get("best_iteration")
    ui.kv(
        [
            ("Version", ui.esc(ctx.version)),
            ("Inputs", f"{len(ctx.bundle.feature_names)} engineered features"),
            (
                "Hyperparameters",
                ui.esc(
                    f"depth {hp.get('max_depth')}, learning rate {hp.get('learning_rate')}, "
                    f"subsample {hp.get('subsample')}, colsample {hp.get('colsample_bytree')}"
                ),
            ),
            (
                "Trees used",
                ui.esc(
                    f"{int(best) + 1:,} of {hp.get('n_estimators'):,} (cap reached)"
                    if best is not None and int(best) + 1 >= hp.get("n_estimators", 0)
                    else f"{int(best) + 1:,}"
                    if best is not None
                    else "—"
                ),
            ),
            ("Calibration", ui.esc(m.get("calibration", "—"))),
            ("Threshold", f"{ctx.threshold:.4f} (minimum hypothetical cost on validation)"),
            ("Training window", f"{m['data']['windows']['train']['rows']:,} rows · days 1–120"),
        ]
    )
    st.write("")
    st.markdown(
        "**Selection rule (declared before training).** The candidate with the highest validation PR-AUC "
        "wins. Candidates whose PR-AUC reaches the leader's 95% confidence-interval lower bound count as "
        "tied, and the fastest of the tied candidates is chosen."
    )
    if sel:
        tied = sel["tied_candidates"]
        n_tied = len(tied) if isinstance(tied, list) else int(tied)
        st.caption(
            f"Validation leader: {sel['leader'].replace('__', ' · ')} (PR-AUC {sel['leader_val_pr_auc']:.4f}). "
            f"{n_tied} candidates "
            f"statistically tied, so the faster one was selected. Choice locked "
            f"{sel['locked_utc'][:19].replace('T', ' ')} UTC, before any holdout scoring."
        )


#: How the classifier handled the class imbalance, in words.
STRATEGY = {"class_weight": "class-weighted", "undersample": "undersampled", "none": "unweighted"}


def _headline(ctx) -> None:
    m = ctx.bundle.metadata
    ho = m.get("holdout", {})
    h = _curves("holdout")
    lo, hi = ho.get("pr_auc_ci95", [np.nan, np.nan])
    t = threshold_metrics(h["y"], h["p"], ctx.threshold) if h is not None else {}
    ui.metrics(
        [
            (
                "Selected model",
                "XGBoost",
                f"{STRATEGY.get(m['model']['strategy'], m['model']['strategy'])} · "
                f"{m.get('calibration', '')} calibration",
            ),
            ("PR-AUC", f"{ho.get('pr_auc', np.nan):.3f}", f"holdout · 95% CI {lo:.3f}–{hi:.3f}"),
            (
                "ROC-AUC",
                f"{h['rank']['roc_auc']:.3f}" if h else "—",
                f"holdout · fraud rate {ho.get('base_rate', np.nan):.2%}",
            ),
            ("Precision", ui.pct(t.get("precision")), f"holdout at threshold {ctx.threshold:.3f}"),
            ("Recall", ui.pct(t.get("recall")), f"holdout at threshold {ctx.threshold:.3f}"),
        ]
    )
    if t:
        base = ho.get("base_rate", np.nan)
        ui.note(
            "<b>How to read these figures.</b> PR-AUC (0 to 1) measures how well the model ranks frauds above "
            f"legitimate transactions across all thresholds; a random ranking would score about {base:.3f} here, "
            "the fraud rate. ROC-AUC is the chance that a randomly chosen fraud scores higher than a randomly "
            f"chosen legitimate transaction. At the review threshold, {t['precision']:.0%} of flagged "
            f"transactions were fraud (precision) and {t['recall']:.0%} of all frauds were flagged (recall). "
            + be.term(
                "Every figure comes from the labelled holdout; the Kaggle test set has no labels and is never used "
                "to measure accuracy."
            )
        )
        if be.synthetic_demo():
            ui.note(
                "<b>Synthetic demo model.</b> These figures describe a model trained and evaluated on artificially "
                "generated transactions in this demo. They are not the project's IEEE-CIS results, which are not "
                "published.",
                "warn",
            )
        st.write("")


def _performance(ctx) -> None:
    v, h = _curves("validation"), _curves("holdout")
    if v is None or h is None:
        ui.note("Validation and holdout scores are not available in this deployment.", "warn")
        return
    thr = ctx.threshold
    rows = []
    for name, c in (
        ("Validation (selection, calibration, threshold)", v),
        ("Holdout (untouched until the end)", h),
    ):
        t = threshold_metrics(c["y"], c["p"], thr)
        rows.append(
            {
                "Window": name,
                "PR-AUC": c["rank"]["pr_auc"],
                "ROC-AUC": c["rank"]["roc_auc"],
                "Precision": t["precision"],
                "Recall": t["recall"],
                "F1": t["f1"],
                "Alert rate": t["alert_rate"],
                "Fraud rate": c["rank"]["base_rate"],
                "Rows": c["rank"]["n"],
            }
        )
    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        ui.section("Precision–recall curve", "The dot marks the holdout at the locked threshold.")
        fig = go.Figure()
        for name, c in (("validation", v), ("holdout", h)):
            r, p = c["pr"]
            fig.add_scatter(
                x=r,
                y=p,
                mode="lines",
                name=f"{name} · AP {c['rank']['pr_auc']:.3f}",
                line=dict(color=WIN_COLORS[name], width=2),
                hovertemplate="recall %{x:.2f} · precision %{y:.2f}<extra></extra>",
            )
        fig.add_hline(y=h["rank"]["base_rate"], line=dict(color=ui.FAINT, dash="dot", width=1))
        tm = threshold_metrics(h["y"], h["p"], thr)
        fig.add_scatter(
            x=[tm["recall"]],
            y=[tm["precision"]],
            mode="markers",
            name="holdout at threshold",
            marker=dict(size=10, color=ui.TEXT, line=dict(color=ui.PANEL, width=2)),
            hovertemplate=f"threshold {thr:.3f}<br>recall %{{x:.3f}} · precision %{{y:.3f}}<extra></extra>",
        )
        fig.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            yaxis_range=[0, 1.02],
        )
        st.plotly_chart(ui.style(fig, 340), width="stretch", config=CFG)
    with c2, st.container(border=True):
        ui.section("ROC curve", "Dotted diagonal: random ranking.")
        fig = go.Figure()
        for name, c in (("validation", v), ("holdout", h)):
            f, t = c["roc"]
            fig.add_scatter(
                x=f,
                y=t,
                mode="lines",
                name=f"{name} · AUC {c['rank']['roc_auc']:.3f}",
                line=dict(color=WIN_COLORS[name], width=2),
                hovertemplate="FPR %{x:.3f} · TPR %{y:.3f}<extra></extra>",
            )
        fig.add_scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color=ui.FAINT, dash="dot", width=1),
            showlegend=False,
            hoverinfo="skip",
        )
        fig.update_layout(
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
        )
        st.plotly_chart(ui.style(fig, 340), width="stretch", config=CFG)
    c3, c4 = st.columns([1, 1.35], gap="large")
    with c3, st.container(border=True):
        ui.section("Confusion matrix", f"Holdout at the locked threshold {thr:.3f}.")
        t = threshold_metrics(h["y"], h["p"], thr)
        z = [[t["tn"], t["fp"]], [t["fn"], t["tp"]]]
        txt = [[f"TN<br>{t['tn']:,}", f"FP<br>{t['fp']:,}"], [f"FN<br>{t['fn']:,}", f"TP<br>{t['tp']:,}"]]
        fig = go.Figure(
            go.Heatmap(
                z=np.log10(np.array(z) + 1),
                x=["Not flagged", "Flagged"],
                y=["Not fraud", "Fraud"],
                text=txt,
                texttemplate="%{text}",
                textfont=dict(size=16, color=ui.STRONG, family=ui.MONO),
                colorscale=[[0, ui.PANEL], [1, ui.ACCENT_DIM]],
                showscale=False,
                hovertemplate="%{y} / %{x}<extra></extra>",
                xgap=2,
                ygap=2,
            )
        )
        fig.update_layout(yaxis=dict(autorange="reversed", title="Dataset label"), xaxis_title="Model")
        st.plotly_chart(ui.style(fig, 340), width="stretch", config=CFG)
        flagged, frauds = t["tp"] + t["fp"], t["tp"] + t["fn"]
        if t["tp"]:
            st.markdown(
                f"Of {flagged:,} flagged transactions, **{t['fp']:,} were legitimate**: about "
                f"{t['fp'] / t['tp']:.1f} false alarms for every fraud caught. {t['fn']:,} of {frauds:,} frauds "
                f"({t['fn'] / frauds:.0%}) were not flagged."
            )

    with c4, st.container(border=True):
        ui.section(
            "Threshold explorer", "Validation window only; the locked threshold is unchanged by this control."
        )
        st.session_state.setdefault(P + "thr", float(thr))  # exact locked value, not a rounded one
        x = st.slider("Try a threshold", 0.005, 0.95, key=P + "thr", step=0.001, format="%.4f")
        t = threshold_metrics(v["y"], v["p"], x)
        ui.metrics(
            [
                ("Precision", ui.pct(t["precision"]), "validation"),
                ("Recall", ui.pct(t["recall"]), "validation"),
                ("Alerts", ui.num(t["tp"] + t["fp"]), ui.pct(t["alert_rate"]) + " of rows"),
                ("Missed fraud", ui.num(t["fn"]), f"of {t['tp'] + t['fn']:,}"),
            ],
            cols=2,
        )
    sweep = be.report_csv("model/threshold_sweep_validation.csv")
    with st.expander("Threshold sweep: precision, recall and alert rate"):
        if sweep is not None:
            fig = go.Figure()
            for col, name, color in (
                ("precision", "Precision", ui.SERIES[0]),
                ("recall", "Recall", ui.SERIES[1]),
                ("alert_rate", "Alert rate", ui.SERIES[2]),
            ):
                fig.add_scatter(
                    x=sweep["threshold"],
                    y=sweep[col],
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=2),
                )
            fig.add_vline(x=thr, line=dict(color=ui.TEXT, width=1, dash="dot"))
            fig.add_vline(x=x, line=dict(color=ui.ACCENT_SOFT, width=1))
            fig.add_annotation(
                x=thr,
                y=1,
                yref="paper",
                text="locked",
                showarrow=False,
                xanchor="left",
                font=dict(size=12, color=ui.MUTED),
            )
            fig.update_layout(
                xaxis=dict(type="log", title="Threshold (log)"),
                yaxis=dict(tickformat=".0%"),
                hovermode="x unified",
            )
            st.plotly_chart(ui.style(fig, 300), width="stretch", config=CFG)
    with st.expander("Validation and holdout side by side"):
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(format="%.3f")
                for k in ("PR-AUC", "ROC-AUC", "Precision", "Recall", "F1")
            }
            | {k: st.column_config.NumberColumn(format="percent") for k in ("Alert rate", "Fraud rate")},
        )
        st.caption(
            f"Precision, recall, F1 and alert rate at the locked threshold {thr:.4f}. Validation probabilities are "
            "in-sample for the calibrator (fitted on validation); ranking metrics are unaffected."
        )


def _calibration(ctx) -> None:
    h = _curves("holdout")
    s = be.report_json("model/summary.json") or {}
    hs = s.get("holdout_selected", {})
    c1, c2 = st.columns([1.3, 1], gap="medium")
    with c1:
        ui.section(
            "Reliability on the holdout",
            "Do the probabilities mean what they say? Points on the dotted diagonal are well calibrated.",
        )
        if h is not None:
            rt = reliability_table(h["y"], h["p"], n_bins=15)
            mp = "mean_predicted" if "mean_predicted" in rt.columns else rt.columns[0]
            fo = "observed_rate" if "observed_rate" in rt.columns else rt.columns[1]
            fig = go.Figure()
            fig.add_scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(color=ui.FAINT, dash="dot", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
            fig.add_scatter(
                x=rt[mp],
                y=rt[fo],
                mode="lines+markers",
                line=dict(color=ui.SERIES[1], width=2),
                marker=dict(size=9, line=dict(color=ui.PANEL, width=2)),
                name="holdout",
                hovertemplate="predicted %{x:.3f} · observed %{y:.3f}<extra></extra>",
            )
            fig.update_layout(
                xaxis=dict(type="log", title="Mean predicted probability (log)"),
                yaxis=dict(type="log", title="Observed fraud rate (log)"),
            )
            st.plotly_chart(ui.style(fig, 360), width="stretch", config=CFG)
    with c2:
        ui.section("Calibration method", "Fitted on the first half of validation, compared on the second.")
        st.markdown(
            "Calibration adjusts the raw model output so that a score of, say, 10% corresponds to roughly 10 "
            "frauds in every 100 transactions given that score. It changes the probabilities, not the order "
            "of the transactions, so PR-AUC and ROC-AUC are unaffected."
        )
        st.caption(
            f"Method chosen: {hs.get('calibration_method', '—')}. Holdout PR-AUC after calibration: "
            f"{hs.get('pr_auc_after_calibration', np.nan):.4f}. Each point groups transactions with similar "
            "scores (15 equal-sized groups)."
        )
        pm = hs.get("probability_metrics_by_method")
        if isinstance(pm, dict):
            with st.expander("Method comparison"):
                st.dataframe(
                    pd.DataFrame(pm).T.reset_index().rename(columns={"index": "Method (holdout)"}),
                    hide_index=True,
                    width="stretch",
                )
        img = be.figure_path("model_calibration_holdout.png")
        if img:
            with st.expander("Reliability figure from the model report"):
                st.image(str(img))


def _comparison() -> None:
    c = be.report_csv("model/candidates_validation_and_holdout.csv")
    sel = (be.report_json("model/selection.json") or {}).get("selected")
    if c is None:
        ui.note("Candidate results missing.", "warn")
        return
    c = c.sort_values("val_pr_auc", ascending=True).tail(18)
    fig = go.Figure()
    fig.add_bar(
        y=c["label"],
        x=c["val_pr_auc"],
        orientation="h",
        name="Validation PR-AUC (95% CI)",
        marker_color=[ui.ACCENT if lbl == sel else ui.SERIES[0] for lbl in c["label"]],
        marker_opacity=[1 if lbl == sel else 0.55 for lbl in c["label"]],
        error_x=dict(
            type="data",
            array=c["val_pr_auc_ci_high"] - c["val_pr_auc"],
            arrayminus=c["val_pr_auc"] - c["val_pr_auc_ci_low"],
            color=ui.MUTED,
            thickness=1,
        ),
        hovertemplate="%{y}<br>validation PR-AUC %{x:.4f}<extra></extra>",
    )
    fig.add_scatter(
        y=c["label"],
        x=c["holdout_pr_auc"],
        mode="markers",
        name="Holdout PR-AUC (after lock)",
        marker=dict(symbol="diamond", size=9, color=ui.SERIES[1], line=dict(color=ui.PANEL, width=1)),
        hovertemplate="%{y}<br>holdout PR-AUC %{x:.4f}<extra></extra>",
    )
    fig.update_layout(xaxis_title="PR-AUC", yaxis=dict(tickfont=dict(size=10)), barmode="overlay")
    st.plotly_chart(ui.style(fig, max(380, 26 * len(c) + 80)), width="stretch", config=CFG)
    st.caption(
        "Bright bar: the selected model. Holdout scores of the other candidates were computed after the choice "
        "was locked and are shown for reference only; they played no part in the selection."
    )
    t = c.sort_values("val_pr_auc", ascending=False)[
        [
            "label",
            "family",
            "strategy",
            "val_pr_auc",
            "val_roc_auc",
            "holdout_pr_auc",
            "infer_ms_per_1k",
            "fit_seconds",
        ]
    ]
    st.dataframe(
        t.rename(
            columns={
                "label": "Candidate",
                "val_pr_auc": "Val PR-AUC",
                "val_roc_auc": "Val ROC-AUC",
                "holdout_pr_auc": "Holdout PR-AUC",
                "infer_ms_per_1k": "ms / 1k rows",
                "fit_seconds": "Fit (s)",
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format="%.4f")
            for k in ("Val PR-AUC", "Val ROC-AUC", "Holdout PR-AUC")
        }
        | {
            "ms / 1k rows": st.column_config.NumberColumn(format="%.1f"),
            "Fit (s)": st.column_config.NumberColumn(format="%.0f"),
        },
    )


def _explainability() -> None:
    gi = be.report_csv("explainability/global_importance.csv")
    xs = be.report_json("explainability/summary.json") or {}
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        ui.section(
            "Feature importance",
            "Average size of each input's effect on the score, on "
            + (
                f"{n_rows:,} holdout transactions."
                if (n_rows := (xs.get("sample") or {}).get("rows"))
                else "holdout transactions."
            ),
        )
        if gi is not None:
            st.session_state.setdefault(P + "topn", 15)
            n = st.select_slider("Inputs shown", [10, 15, 20, 30], key=P + "topn")
            t = gi.head(n).iloc[::-1]
            fig = go.Figure(
                go.Bar(
                    y=[feature_label(f) for f in t["feature"]],
                    x=t["mean_abs_shap"],
                    orientation="h",
                    marker_color=ui.SERIES[0],
                    customdata=np.c_[t["feature"], t["description"], t["missing_rate"]],
                    hovertemplate="%{y}: %{x:.3f}<br>input: %{customdata[0]}<br>%{customdata[1]}<br>missing in "
                    "%{customdata[2]:.1%} of rows<extra></extra>",
                )
            )
            fig.update_layout(
                xaxis_title="Average effect on the score (mean |SHAP|, log-odds)",
                yaxis=dict(tickfont=dict(size=13, color=ui.TEXT, family=ui.SANS)),
            )
            st.plotly_chart(ui.style(fig, 28 * n + 80), width="stretch", config=CFG)
    with c2:
        ui.section("How to read the explanations")
        st.markdown(
            "SHAP splits each score into one contribution per input: how much that input pushed this "
            "transaction's score up or down compared with the average transaction. The contributions add "
            "up exactly to the score.\n\n"
            "Importance is the average size of those pushes, so it shows which inputs the model relies on "
            "most. It does not show direction, and it is not evidence that an input causes fraud.\n\n"
            "Many inputs are anonymized by the data provider. They keep a neutral name such as "
            "*Anonymized Transaction Signal 13*; their business meaning is not known."
        )
        st.caption(
            f"Check: contributions add up to each score within {xs.get('additivity_max_error', np.nan):.1e}, and "
            "the standard shap package gives the same values."
        )
    ui.section(
        "SHAP summary and dependence",
        "Beeswarm: one dot per transaction and input; right of centre raises the score. "
        "Dependence: how an input's value relates to its effect.",
    )
    figs = [("shap_summary_beeswarm.png", "Beeswarm"), ("shap_dependence.png", "Dependence")]
    tabs = st.tabs([n for _, n in figs])
    for tab, (f, _) in zip(tabs, figs, strict=True):
        with tab:
            p = be.figure_path(f)
            st.image(str(p), width="stretch") if p else st.caption("Figure not available.")
    if gi is not None:
        with st.expander("Technical names: display label and original model input"):
            _technical_names(gi, xs)
    cases = be.report_json("explainability/cases.json")
    if cases:
        with st.expander("Case studies: four rule-selected holdout transactions explained"):
            st.caption(
                "A: top-scoring fraud · B: top false alarm · C: largest missed fraud · D: just above threshold"
            )
            st.session_state.setdefault(P + "case", cases[0]["case"])
            pick = st.segmented_control(
                "Case",
                [c["case"] for c in cases],
                key=P + "case",
                format_func=lambda k: next(c["title"].split(":")[0] for c in cases if c["case"] == k),
            )
            case = next((c for c in cases if c["case"] == pick), cases[0])
            st.markdown(f"**{ui.esc(case['title'])}**")
            listed = sum(r["shap_log_odds"] for r in case["reasons"])
            resp = {
                "reasons": case["reasons"],
                "base_log_odds": case["base_log_odds"],
                "model_log_odds": case["margin_log_odds"],
                "other_inputs_log_odds": case["margin_log_odds"] - case["base_log_odds"] - listed,
            }
            a, b = st.columns([1.3, 1], gap="medium")
            with a:
                st.plotly_chart(cp.waterfall(resp, 380), width="stretch", config=CFG)
            with b:
                ui.kv(
                    [
                        ("Transaction", str(case["transaction_id"])),
                        ("Amount", ui.money(case["amount"])),
                        ("Product", ui.esc(case["product"])),
                        ("Model estimate", ui.prob(case["probability"])),
                        ("Dataset label", "Fraud" if case["label_isFraud"] else "Not fraud"),
                    ]
                )
                st.markdown(
                    ui.narrative_md(
                        explain_text(
                            be.labelled(case["reasons"]),
                            case["probability"],
                            case["threshold"],
                            resp["other_inputs_log_odds"],
                        )
                    )
                )


def _technical_names(gi: pd.DataFrame, xs: dict) -> None:
    """Every input shown in the charts above: its label, original column name and what is known of it."""
    shown = list(dict.fromkeys([*gi["feature"].head(30), *xs.get("dependence_features", [])]))
    t = pd.DataFrame(
        {
            "Display label": [feature_label(f) for f in shown],
            "Model input": shown,
            "What it is": [
                anonymized_note(f) or d
                for f, d in zip(shown, gi.set_index("feature")["description"].reindex(shown), strict=True)
            ],
        }
    )
    st.caption(
        "Labels are for reading only; the model, SHAP values and API use the original names. Anonymized "
        "inputs carry only the data provider's description of their group."
    )
    st.dataframe(t, hide_index=True, width="stretch", height=38 + 35 * min(len(t), 12))


def _robustness() -> None:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        ui.section("Stability across time", "rolling-origin folds before the holdout")
        st_ = be.report_csv("model/stability_rolling_origin.csv")
        if st_ is not None:
            fig = go.Figure(
                go.Bar(
                    x=[f"fold {f}" for f in st_["fold"]],
                    y=st_["eval_pr_auc"],
                    marker_color=ui.SERIES[0],
                    text=[f"{v:.3f}" for v in st_["eval_pr_auc"]],
                    textposition="outside",
                    customdata=np.c_[st_["train_rows"], st_["eval_rows"], st_["eval_fraud"]],
                    hovertemplate="%{x}: PR-AUC %{y:.3f}<br>train %{customdata[0]:,} · eval "
                    "%{customdata[1]:,} (%{customdata[2]:,} fraud)<extra></extra>",
                )
            )
            fig.update_layout(yaxis=dict(range=[0, 1], title="PR-AUC"))
            st.plotly_chart(ui.style(fig, 300), width="stretch", config=CFG)
        ui.section("Freshness experiment", "holdout PR-AUC")
        g = be.report_csv("model/gap_experiment.csv")
        if g is not None:
            st.dataframe(
                g.rename(
                    columns={
                        "experiment": "Experiment",
                        "holdout_pr_auc": "PR-AUC",
                        "holdout_roc_auc": "ROC-AUC",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                },
            )
    with c2:
        ui.section(
            "Holdout performance by segment", "PR-AUC with 95% CI; the dotted line is the whole holdout"
        )
        seg = be.report_csv("model/segments_holdout.csv")
        if seg is not None:
            allv = float(seg.loc[seg["segment"] == "all", "pr_auc"].iloc[0])
            s = seg[seg["segment"] != "all"].iloc[::-1]
            fig = go.Figure(
                go.Bar(
                    y=s["segment"],
                    x=s["pr_auc"],
                    orientation="h",
                    marker_color=ui.SERIES[0],
                    error_x=dict(
                        type="data",
                        array=s["pr_auc_ci_high"] - s["pr_auc"],
                        arrayminus=s["pr_auc"] - s["pr_auc_ci_low"],
                        color=ui.MUTED,
                        thickness=1,
                    ),
                    customdata=np.c_[s["rows"], s["fraud"], s["roc_auc"]],
                    hovertemplate="%{y}<br>PR-AUC %{x:.3f} · ROC-AUC %{customdata[2]:.3f}<br>"
                    "%{customdata[0]:,} rows · %{customdata[1]:,} fraud<extra></extra>",
                )
            )
            fig.add_vline(x=allv, line=dict(color=ui.ACCENT_SOFT, dash="dot", width=1))
            fig.update_layout(xaxis=dict(range=[0, 1], title="PR-AUC"), yaxis=dict(tickfont=dict(size=11)))
            st.plotly_chart(ui.style(fig, 330), width="stretch", config=CFG)
            st.caption(
                "PR-AUC depends on each segment's fraud rate, so compare segments with their base rates in "
                "mind (hover for ROC-AUC, which does not)."
            )
        ui.section("Hypothetical cost sensitivity", "assumed costs, not business figures")
        cs = be.report_csv("model/cost_sensitivity_holdout.csv")
        if cs is not None:
            st.dataframe(
                cs[
                    [
                        "alert_cost",
                        "threshold_from_validation",
                        "holdout_precision",
                        "holdout_recall",
                        "holdout_alert_rate",
                        "holdout_cost_index_vs_flag_nothing",
                    ]
                ].rename(
                    columns={
                        "alert_cost": "Assumed $ per alert",
                        "threshold_from_validation": "Threshold (validation)",
                        "holdout_precision": "Precision",
                        "holdout_recall": "Recall",
                        "holdout_alert_rate": "Alert rate",
                        "holdout_cost_index_vs_flag_nothing": "Cost index vs no model",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    k: st.column_config.NumberColumn(format="%.3f")
                    for k in ("Threshold (validation)", "Precision", "Recall", "Cost index vs no model")
                }
                | {"Alert rate": st.column_config.NumberColumn(format="percent")},
            )


def _limitations() -> None:
    p = be.settings().reports_dir.parent / "docs" / "model_card.md"
    if not p.is_file():
        st.caption("The model card is not available in this deployment.")
        return
    text = p.read_text()
    m = re.search(r"## Limitations and risks\n(.*?)(\n## |\Z)", text, flags=re.S)
    st.markdown(m.group(1) if m else "Limitations section not found in the model card.")
    st.caption("From the model card.")


def render() -> None:
    ctx = be.require(need_store=False)
    if ctx is None:
        return
    ui.restore(P)
    ui.page_header(
        "Model Lab",
        "How well the selected model performs. Validation drove every choice; the holdout was scored once, "
        "after the choice was locked.",
    )
    _headline(ctx)
    tabs = st.tabs(["Performance", "Calibration", "Feature importance & SHAP", "Details"])
    with tabs[0]:
        _performance(ctx)
    with tabs[1]:
        _calibration(ctx)
    with tabs[2]:
        _explainability()
    with tabs[3]:
        with st.expander("Model details and selection rule", expanded=True):
            _dossier(ctx)
        with st.expander("Candidate comparison"):
            _comparison()
        with st.expander("Robustness: time, segments and cost"):
            _robustness()
        with st.expander("Limitations"):
            _limitations()
    ui.remember(P)
