"""Model Operations: service health, data quality, drift, score stability, labelled performance and
event processing. Everything shown is read from real checks and saved monitoring runs; anything
without data says so (e.g. performance on the Kaggle test period, which has no labels).
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import backend as be
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

from fraud_detection.data.acquisition import check_raw_data
from fraud_detection.explainability.labels import feature_label
from fraud_detection.monitoring.drift import PSI_MAJOR, PSI_MODERATE
from fraud_detection.monitoring.performance import labelled_performance
from fraud_detection.serving import event_reasons

P = "op_"
CFG = {"displayModeBar": False}
WINDOW_LABEL = {
    "train": "Train",
    "validation": "Validation",
    "holdout": "Holdout",
    "test": be.term("Kaggle test"),
}
WINDOW_COLOR = {
    "validation": ui.SERIES[0],
    "holdout": ui.SERIES[1],
    "test": ui.SERIES[2],
    "train": ui.SERIES[3],
}
DRIFT_COLOR = {"stable": ui.OK, "moderate": ui.WARN, "major": ui.CRIT, "unknown": ui.MUTED}


LEVEL_COLOR = ui.LEVEL_COLORS


def _cards(items: list[tuple[str, str, str, str]]) -> None:
    """Status cards: (title, state, level, one-line detail). The state is always written out."""
    cells = "".join(
        f'<div class="fl-metric{" c0" if i == 0 else ""}"><div class="k">{ui.esc(t)}</div>'
        f'<div class="v" style="font-size:24px;display:flex;align-items:center;gap:.6rem">'
        f'<span class="fl-dot" style="width:10px;height:10px;background:{LEVEL_COLOR[lv]}"></span>{ui.esc(st_)}</div>'
        f'<div class="s">{d}</div></div>'
        for i, (t, st_, lv, d) in enumerate(items)
    )
    st.markdown(
        f'<div class="fl-metrics" style="grid-template-columns:repeat({len(items)},minmax(0,1fr))">{cells}</div>',
        unsafe_allow_html=True,
    )


def _short_label(column: str) -> str:
    """Display label without its bracketed technical note, for one-line alerts."""
    return feature_label(column).split(" (")[0]


def _age(ts: float | None) -> str:
    if ts is None:
        return "never"
    mins = (time.time() - ts) / 60
    return (
        f"{mins:.0f} min ago"
        if mins < 90
        else f"{mins / 60:.1f} h ago"
        if mins < 48 * 60
        else f"{mins / 1440:.0f} days ago"
    )


def _health(ctx, eng, mon: dict | None) -> list[tuple[str, str]]:
    """Draw the four status cards; return (level, message) warnings for the alert list."""
    warn: list[tuple[str, str]] = []
    items = []
    api = be.api_health()
    if api["state"] == "up":
        items.append(("Scoring API", "Online", "ok", f"responded in {api['ms']:.0f} ms"))
    else:
        items.append(("Scoring API", "Offline", "warn", "the dashboard scores in-process with the same code"))
        warn.append(
            (
                "warn",
                "The scoring API is not running. The dashboard scores and explains transactions in-process "
                "with the same code, so results are unchanged.",
            )
        )
    if eng is not None:
        counts = be.scope_counts(ctx.version)
        items.append(("Database", "Connected", "ok", f"{sum(counts.values()):,} scored transactions"))
    else:
        items.append(("Database", "Unavailable", "crit", "the transaction store cannot be reached"))
        warn.append(("crit", "The transaction store is unavailable."))
    b, err = be.bundle()
    if b:
        items.append(
            ("Model", "Loaded", "ok", f"{len(b.feature_names)} inputs · review threshold {b.threshold:.3f}")
        )
    else:
        items.append(("Model", "Missing", "crit", "no trained model found"))
        warn.append(("crit", "No model loaded: scoring and explanations are unavailable."))
    if mon:
        drifted = any(
            v["inputs_by_status"].get("major") or v["score_drift"]["status"] != "stable"
            for v in mon["windows"].values()
        )
        items.append(
            (
                "Monitoring",
                "Drift found" if drifted else "Stable",
                "warn" if drifted else "ok",
                f"last run {_age(be.report_mtime('monitoring/summary.json'))}",
            )
        )
    else:
        items.append(("Monitoring", "Not run", "warn", "no saved monitoring run yet"))
        warn.append(("warn", "No monitoring report yet."))
    _cards(items)
    return warn


def _system_details(ctx, eng) -> None:
    s = be.settings()
    data = check_raw_data(s.raw_dir)
    runs = be.scoring_run_log() if eng is not None else pd.DataFrame()
    api = be.api_health()
    present = sum(f.present for f in data.files)
    raw = (
        f"All {len(data.files)} source files present; column headers checked"
        if data.state == "ready"
        else f"{present} of {len(data.files)} source files present ({data.state})"
    )
    api_text = "Responding" if api["state"] == "up" else "Not reachable; the dashboard scores in-process"
    rows = [
        ("Model version", ui.esc(ctx.version)),
        ("Source data", ui.esc(raw)),
        ("Scoring API", ui.esc(api_text)),
    ]
    if len(runs):
        last = runs.iloc[0]
        rows.append(
            (
                "Last batch scoring",
                ui.esc(
                    f"{WINDOW_LABEL.get(last['window'], last['window'])} · {int(last['rows']):,} transactions · "
                    f"{pd.Timestamp(last['finished_at']):%Y-%m-%d %H:%M} UTC"
                ),
            )
        )
    rows += [
        (
            "Monitoring checks",
            "Input drift, missing data, schema and new category values, score and alert-rate stability, "
            + be.term("labelled performance (holdout only; the Kaggle test period has no labels)"),
        ),
        ("Event intake", "Historical replay and file-based import. No live message broker is connected."),
    ]
    ui.kv(rows)
    detail = api.get("detail") if api["state"] != "up" else None
    st.caption(
        f"Checked {datetime.now(UTC):%H:%M:%S} UTC." + (f" API check: {ui.esc(detail)}." if detail else "")
    )


def _monitoring_run() -> None:
    ui.section(
        "Monitoring run",
        f"Last run {_age(be.report_mtime('monitoring/summary.json'))}.",
    )
    if be.read_only():
        st.caption("Re-running monitoring is disabled in this read-only deployment.")
        return
    st.markdown(
        "Re-running recomputes the drift, missing-data, schema, score-stability and labelled-performance "
        "checks from the saved batch scores. It takes about 20 seconds and does not change the model or any "
        "score."
    )
    if st.button("Re-run monitoring", icon=":material/play_arrow:"):
        from fraud_detection.monitoring import run_monitoring

        with st.spinner("Running monitoring…"):
            try:
                run_monitoring.main()
                be.clear_caches()
                st.toast("Monitoring report regenerated.", icon=":material/check_circle:")
            except Exception as e:  # noqa: BLE001 - shown, not hidden
                ui.note(
                    "<b>The monitoring run did not complete.</b> The previous report is still shown.", "crit"
                )
                with st.expander("Technical details"):
                    st.code(f"{type(e).__name__}: {e}", language=None)


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _attention(mon: dict | None, warn: list) -> None:
    items = list(warn)
    if mon:
        fd = be.report_csv("monitoring/feature_drift.csv")
        for w, v in mon["windows"].items():
            st_ = v["inputs_by_status"]
            if st_.get("major"):
                names = ""
                if fd is not None:
                    top = fd[(fd["window"] == w) & (fd["status"] == "major")].sort_values(
                        "psi", ascending=False
                    )
                    names = ": " + ", ".join(ui.esc(feature_label(f)) for f in top["feature"].head(3))
                items.append(
                    (
                        "crit",
                        f"{WINDOW_LABEL[w]}: {_plural(int(st_['major']), 'monitored input')} shifted strongly "
                        f"from training{names}.",
                    )
                )
            if v["score_drift"]["status"] != "stable":
                items.append(
                    (
                        "warn",
                        f"{WINDOW_LABEL[w]}: the score distribution has shifted ({v['score_drift']['status']}).",
                    )
                )
            if v["labelled_performance"].get("status") == "awaiting_labels":
                items.append(
                    (
                        "info",
                        f"{WINDOW_LABEL[w]}: accuracy cannot be measured yet, because no fraud labels exist for "
                        "this period.",
                    )
                )
        sc = be.report_json("monitoring/schema_check.json")
        if sc:
            hi = [u for u in sc["unseen_categories"] if u["unseen_share"] >= 0.25]
            if hi:
                items.append(
                    (
                        "warn",
                        be.term("Kaggle test: values never seen in training in ")
                        + ", ".join(
                            f"{ui.esc(_short_label(u['column']))} ({u['unseen_share']:.0%})" for u in hi[:4]
                        )
                        + ".",
                    )
                )
    ev = be.event_runs()
    if len(ev) and ev["rejected"].sum():
        n = int(ev["rejected"].sum())
        items.append(
            (
                "info",
                f"Event processing: {_plural(n, 'event')} failed validation and "
                f"{'was' if n == 1 else 'were'} not scored (see Event processing).",
            )
        )
    if len(ev) and ev["failed"].sum():
        items.append(("warn", f"Event processing: {_plural(int(ev['failed'].sum()), 'processing failure')}."))
    if not items:
        items.append(("ok", "No open warnings."))
    color = ui.LEVEL_COLORS
    word = {"crit": "Major", "warn": "Warning", "info": "Note", "ok": "OK"}
    order = {"crit": 0, "warn": 1, "info": 2, "ok": 3}
    st.markdown(
        "".join(
            f'<div class="fl-reason" style="grid-template-columns:12px 1fr auto">'
            f'<span class="dot" style="background:{color[lv]}"></span><span>{msg}</span>'
            f'<span style="color:{color[lv]};font-size:13px;font-weight:600">{word[lv]}</span></div>'
            for lv, msg in sorted(items, key=lambda x: order[x[0]])
        ),
        unsafe_allow_html=True,
    )


def _drift_tab(mon: dict) -> None:
    fd = be.report_csv("monitoring/feature_drift.csv")
    wk = be.report_csv("monitoring/feature_drift_weekly.csv")
    if fd is None:
        ui.note("Run the monitoring report first.", "warn")
        return
    st.session_state.setdefault(P + "win", "test")
    w = (
        st.segmented_control(
            "Compared window", ["validation", "holdout", "test"], key=P + "win", format_func=WINDOW_LABEL.get
        )
        or "test"
    )
    part = fd[fd["window"] == w].sort_values("psi", ascending=False)
    counts = part["status"].value_counts()
    top = part.head(12).iloc[::-1]
    c1, c2 = st.columns([1.9, 1], gap="large")
    with c1, st.container(border=True):
        ui.section(
            "Input drift against training",
            f"Population Stability Index of the 12 most-shifted of {len(part)} monitored inputs.",
        )
        fig = go.Figure(
            go.Bar(
                y=[feature_label(f) for f in top["feature"]],
                x=top["psi"],
                orientation="h",
                marker_color=[DRIFT_COLOR[s] for s in top["status"]],
                customdata=np.c_[top["status"], top["missing_ref"], top["missing_cur"], top["feature"]],
                hovertemplate="%{y}: PSI %{x:.3f} (%{customdata[0]})<br>input: %{customdata[3]}<br>missing "
                "%{customdata[1]:.1%} → %{customdata[2]:.1%}<extra></extra>",
            )
        )
        for x, lbl, side in ((PSI_MODERATE, "moderate", "right"), (PSI_MAJOR, "major", "left")):
            fig.add_vline(x=x, line=dict(color=ui.MUTED, dash="dot", width=1))
            fig.add_annotation(
                x=x,
                y=1.0,
                yref="paper",
                yanchor="bottom",
                xanchor=side,
                text=f" {lbl} " if side == "left" else f"{lbl} ",
                showarrow=False,
                font=dict(size=12, color=ui.MUTED),
            )
        fig.update_layout(
            xaxis_title="PSI",
            xaxis=dict(range=[0, max(PSI_MAJOR * 1.2, float(top["psi"].max()) * 1.08)]),
            margin=dict(t=36),
            yaxis=dict(tickfont=dict(size=13, color=ui.TEXT, family=ui.SANS)),
        )
        st.plotly_chart(ui.style(fig, 420), width="stretch", config=CFG)
    with c2, st.container(border=True):
        ui.section("Drift status", f"{WINDOW_LABEL[w]} window against the training window.")
        st.markdown(
            "".join(
                f'<div class="fl-sys" style="border:none;padding:.25rem 0"><div class="r" style="font-size:15px;color:{ui.TEXT}">'
                f'<span class="fl-dot" style="background:{DRIFT_COLOR[k]}"></span>{k.capitalize()}'
                f'<b style="color:{ui.TEXT};font-size:15px;font-family:inherit;text-transform:none;letter-spacing:0">'
                f"{_plural(int(counts.get(k, 0)), 'input')}</b></div></div>"
                for k in ("major", "moderate", "stable")
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.caption(
            "The Population Stability Index (PSI) measures how far an input's distribution has moved from "
            "training: stable below 0.10, moderate from 0.10, major from 0.25. Drift means the inputs look "
            "different; it does not by itself mean the model got worse. That needs labels (Labelled performance)."
        )
    with st.expander("Week-by-week drift and the full input table"):
        if wk is not None:
            ww = wk[wk["window"] == w]
            piv = ww.pivot_table(index="feature", columns="period", values="psi")
            piv = piv.reindex([f for f in mon["monitored_inputs"][:10] if f in piv.index])
            fig = go.Figure(
                go.Heatmap(
                    z=piv.to_numpy(),
                    x=[f"w{int(c)}" for c in piv.columns],
                    y=[feature_label(f) for f in piv.index],
                    colorscale=[[0, ui.PANEL], [0.4, ui.ACCENT_DIM], [1, ui.ACCENT_SOFT]],
                    zmin=0,
                    zmax=0.5,
                    colorbar=dict(title="PSI", thickness=10, tickfont=dict(color=ui.MUTED)),
                    xgap=1,
                    ygap=1,
                    hovertemplate="%{y}, %{x}: PSI %{z:.3f}<extra></extra>",
                )
            )
            fig.update_layout(
                xaxis_title="7-day period (dataset clock)",
                yaxis=dict(tickfont=dict(size=13, color=ui.TEXT, family=ui.SANS)),
            )
            ui.section("Week by week", "PSI of the ten most important inputs per 7-day period.")
            st.plotly_chart(ui.style(fig, 360), width="stretch", config=CFG)
        t = part[["feature", "psi", "status", "missing_ref", "missing_cur", "missing_delta"]].copy()
        t.insert(0, "label", [feature_label(f) for f in t["feature"]])
        st.dataframe(
            t.rename(
                columns={
                    "label": "Input",
                    "feature": "Model input",
                    "psi": "PSI",
                    "status": "Status",
                    "missing_ref": "Missing (train)",
                    "missing_cur": "Missing (window)",
                    "missing_delta": "Change",
                }
            ),
            hide_index=True,
            width="stretch",
            height=320,
            column_config={
                "PSI": st.column_config.NumberColumn(format="%.3f"),
                "Missing (train)": st.column_config.NumberColumn(format="percent"),
                "Missing (window)": st.column_config.NumberColumn(format="percent"),
                "Change": st.column_config.NumberColumn(format="%+.3f"),
            },
        )


def _missing_tab() -> None:
    mw = be.report_csv("monitoring/missingness_weekly.csv")
    mc = be.report_csv("monitoring/missingness.csv")
    if mw is None or mc is None:
        ui.note("Run the monitoring report first.", "warn")
        return
    fams = list(mw["family"].unique())
    st.session_state.setdefault(P + "fams", fams[:4])
    sel = st.multiselect("Field groups to compare (up to four)", fams, key=P + "fams", max_selections=4)
    with st.container(border=True):
        ui.section("Missing share per week, across all windows", "Dotted lines mark the window boundaries.")
        fig = go.Figure()
        mw = mw.sort_values("period")
        for i, fam in enumerate(sel):
            part = mw[mw["family"] == fam].groupby("period", as_index=False)["missing_share"].mean()
            fig.add_scatter(
                x=part["period"],
                y=part["missing_share"],
                mode="lines",
                name=fam,
                line=dict(color=ui.SERIES[i], width=2),
                hovertemplate=f"{fam}<br>period %{{x}}: %{{y:.1%}} missing<extra></extra>",
            )
        for w in ("validation", "holdout", "test"):
            first = mw.loc[mw["window"] == w, "period"].min()
            if pd.notna(first):
                fig.add_vline(x=first - 0.5, line=dict(color=ui.FAINT, dash="dot", width=1))
                fig.add_annotation(
                    x=first,
                    y=1.04,
                    yref="paper",
                    text=WINDOW_LABEL[w],
                    showarrow=False,
                    xanchor="left",
                    font=dict(size=12, color=ui.MUTED),
                )
        fig.update_layout(xaxis_title="7-day period", yaxis=dict(tickformat=".0%", title="Missing share"))
        st.plotly_chart(ui.style(fig, 360), width="stretch", config=CFG)
    mc_flag = mc[mc["window"] == "test"]
    if int(mc_flag["flagged"].sum()):
        ui.note(
            f"<b>{int(mc_flag['flagged'].sum())} of {len(mc_flag)} raw columns</b> changed their missing share by "
            + be.term("10 points or more in the Kaggle test period against training."),
            "warn",
        )
    with st.expander("Largest changes against training, by column"):
        st.session_state.setdefault(P + "mwin", "test")
        w = (
            st.segmented_control(
                "Window", ["validation", "holdout", "test"], key=P + "mwin", format_func=WINDOW_LABEL.get
            )
            or "test"
        )
        part = mc[mc["window"] == w]
        st.caption(f"{int(part['flagged'].sum())} of {len(part)} columns flagged.")
        part = part.assign(label=[feature_label(c) for c in part["column"]])
        st.dataframe(
            part.head(40)[["label", "column", "missing_ref", "missing_cur", "delta", "flagged"]].rename(
                columns={
                    "label": "Field",
                    "column": "Source column",
                    "missing_ref": "Train",
                    "missing_cur": WINDOW_LABEL[w],
                    "delta": "Change",
                    "flagged": "Flagged",
                }
            ),
            hide_index=True,
            width="stretch",
            height=300,
            column_config={
                "Train": st.column_config.NumberColumn(format="percent"),
                WINDOW_LABEL[w]: st.column_config.NumberColumn(format="percent"),
                "Change": st.column_config.NumberColumn(
                    format="%+.3f", help="Change in the missing share, as a fraction (0.10 = 10 points)."
                ),
            },
        )


def _scores_tab(mon: dict, ctx) -> None:
    sd = be.report_csv("monitoring/score_drift.csv")
    if sd is None:
        ui.note("Run the monitoring report first.", "warn")
        return
    ref = mon["windows"]["validation"]["score_drift"]["alert_rate_ref"]
    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        ui.section("Alert rate per week", f"Dotted line: validation alert rate {ref:.1%}.")
        fig = go.Figure()
        for w in ("validation", "holdout", "test"):
            part = sd[sd["window"] == w]
            fig.add_scatter(
                x=part["period"],
                y=part["alert_rate_cur"],
                mode="lines+markers",
                name=WINDOW_LABEL[w],
                line=dict(color=WINDOW_COLOR[w], width=2),
                marker=dict(size=8),
                customdata=part["n"],
                hovertemplate=f"{WINDOW_LABEL[w]} · period %{{x}}<br>alert rate "
                "%{y:.1%} of %{customdata:,}<extra></extra>",
            )
        fig.add_hline(y=ref, line=dict(color=ui.FAINT, dash="dot", width=1))
        fig.update_layout(xaxis_title="7-day period", yaxis=dict(tickformat=".0%", title="Share flagged"))
        st.plotly_chart(ui.style(fig, 320), width="stretch", config=CFG)
    with c2, st.container(border=True):
        ui.section("Risk-band mix per week", "Share of each week's transactions in each alert band.")
        fig = go.Figure()
        for b in ("elevated", "high", "critical"):
            fig.add_bar(
                x=sd["period"],
                y=sd[f"share_{b}"],
                name=ui.BAND_LABELS[b],
                marker_color=ui.BAND_COLORS[b],
                customdata=sd["window"].map(WINDOW_LABEL),
                hovertemplate="%{customdata} · period %{x}<br>"
                + ui.BAND_LABELS[b]
                + ": %{y:.2%}<extra></extra>",
            )
        fig.update_layout(barmode="stack", yaxis=dict(tickformat=".0%"), xaxis_title="7-day period")
        st.plotly_chart(ui.style(fig, 320), width="stretch", config=CFG)
    with st.expander("Score distribution shift per week (PSI)"):
        fig = go.Figure()
        for w in ("validation", "holdout", "test"):
            part = sd[sd["window"] == w]
            fig.add_bar(
                x=part["period"],
                y=part["psi"],
                name=WINDOW_LABEL[w],
                marker_color=WINDOW_COLOR[w],
                hovertemplate=f"{WINDOW_LABEL[w]} · period %{{x}}: PSI %{{y:.3f}}<extra></extra>",
            )
        fig.add_hline(y=PSI_MODERATE, line=dict(color=ui.MUTED, dash="dot", width=1))
        fig.update_layout(xaxis_title="7-day period", yaxis_title="PSI of calibrated scores vs validation")
        st.plotly_chart(ui.style(fig, 300), width="stretch", config=CFG)


def _performance_tab(ctx) -> None:
    pw = be.report_csv("monitoring/performance_weekly.csv")
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1, st.container(border=True):
        ui.section(
            "Labelled performance per week",
            be.term("Validation and holdout; the Kaggle test period has no labels."),
        )
        if pw is not None:
            st.session_state.setdefault(P + "metric", "pr_auc")
            metric = (
                st.segmented_control(
                    "Metric",
                    ["pr_auc", "roc_auc", "precision", "recall"],
                    key=P + "metric",
                    format_func={
                        "pr_auc": "PR-AUC",
                        "roc_auc": "ROC-AUC",
                        "precision": "Precision",
                        "recall": "Recall",
                    }.get,
                )
                or "pr_auc"
            )
            fig = go.Figure()
            for w in ("validation", "holdout"):
                part = pw[(pw["window"] == w) & (pw["status"] == "ok")]
                fig.add_scatter(
                    x=part["day_from"],
                    y=part[metric],
                    mode="lines+markers",
                    name=WINDOW_LABEL[w],
                    line=dict(color=WINDOW_COLOR[w], width=2),
                    marker=dict(size=7),
                    customdata=np.c_[part["available"], part["positives"]],
                    hovertemplate=f"{WINDOW_LABEL[w]} · week from day %{{x}}<br>%{{y:.3f}}<br>"
                    "%{customdata[0]:,} labelled · %{customdata[1]:,} fraud<extra></extra>",
                )
            fig.update_layout(xaxis_title="Week starting day", yaxis=dict(range=[0, 1]))
            st.plotly_chart(ui.style(fig, 320), width="stretch", config=CFG)
    with c2, st.container(border=True):
        ui.section("Delayed-label simulator", "What could be measured on a given day.")
        snap = be.snapshot("holdout", ("TransactionDT", "probability", "isFraud"))
        if snap is None:
            st.caption("Holdout batch scores missing.")
            return
        d0, d1 = int(snap["TransactionDT"].min() // 86400), int(snap["TransactionDT"].max() // 86400) + 1
        st.session_state.setdefault(P + "asof", d1)
        st.session_state.setdefault(P + "delay", 30)
        asof = st.slider("As of day", d0, d1, key=P + "asof")
        delay = st.slider(
            "Label delay (days)",
            0,
            60,
            key=P + "delay",
            help="How long after a transaction its fraud label is assumed to become known.",
        )
        r = labelled_performance(snap, ctx.threshold, asof * 86400, delay)
        ui.strip(
            [
                ("Scored by then", ui.num(r["scored"]), "holdout"),
                ("Labels available", ui.num(r.get("available", 0)), f"{ui.num(r.get('pending', 0))} pending"),
            ],
            cols=2,
        )
        if r["status"] == "ok":
            ui.strip(
                [
                    ("PR-AUC", f"{r['pr_auc']:.3f}", "matured labels"),
                    ("Precision", ui.pct(r["precision"]), ""),
                    ("Recall", ui.pct(r["recall"]), ""),
                    ("ECE", f"{r['ece']:.4f}", "calibration error"),
                ],
                cols=2,
            )
        elif r["status"] == "insufficient_labels":
            ui.note(
                f"Only {r.get('positives', 0)} labelled frauds have matured: too few for a stable estimate "
                "(minimum 30). Status: insufficient labels.",
                "warn",
            )
        else:
            ui.note(
                "No labels have matured yet at this day and delay. Status: <b>awaiting labels</b>; no "
                "performance figure is shown rather than an estimate.",
                "warn",
            )
        st.caption(
            be.term(
                "Kaggle test period: no labels exist, so its performance stays pending; only drift and score "
                "monitoring apply there."
            )
        )


SOURCE_LABEL = {"replay": be.term("Historical replay (Kaggle test)"), "file": "File-based event import"}


def _source(run_id: str) -> str:
    return SOURCE_LABEL.get(str(run_id).split("-")[0], "Event intake")


def _when(ts) -> str:
    return f"{pd.Timestamp(ts):%Y-%m-%d %H:%M}" if pd.notna(ts) else "—"


def _batch_check(compared: int, max_diff) -> str:
    if not compared:
        return "—"
    if pd.notna(max_diff) and float(max_diff) <= 1e-9:
        return f"{compared:,} of {compared:,} match"
    return f"{compared:,} checked · largest difference {float(max_diff):.1e}"


def _events_tab() -> None:
    ui.section(
        "Event processing",
        be.term(
            "Transactions submitted one at a time, replayed from the Kaggle test period or imported from a file."
        ),
    )
    ev = be.event_runs()
    if ev.empty:
        ui.note(
            "No events have been processed yet. Replayed or imported events will appear here with their outcomes."
        )
        return
    ev = ev.copy()
    for c in ("events", "scored", "rejected", "failed", "compared"):
        ev[c] = ev[c].fillna(0).astype(int)
    total, scored = int(ev["events"].sum()), int(ev["scored"].sum())
    rejected, failed = int(ev["rejected"].sum()), int(ev["failed"].sum())
    lat = (ev["mean_latency_ms"] * ev["scored"]).sum() / scored if scored else float("nan")
    compared = int(ev["compared"].sum())
    max_diff = ev["max_diff_vs_batch"].max()
    consistent = compared and pd.notna(max_diff) and float(max_diff) <= 1e-9
    ui.metrics(
        [
            ("Events received", ui.num(total), f"{_plural(len(ev), 'run')}"),
            ("Processed", ui.num(scored), "validated and scored"),
            ("Rejected", ui.num(rejected), "failed validation; not scored"),
            ("Processing failures", ui.num(failed), "valid, but not scored or saved"),
            ("Average time", "—" if lat != lat else f"{lat:.0f} ms", "per processed event"),
            (
                "Batch consistency",
                ("Match" if consistent else "Differs") if compared else "—",
                f"{compared:,} events compared with batch scores" if compared else "no events to compare",
            ),
        ],
        cols=3,
    )
    st.caption(
        "A rejected event failed validation (unreadable, or a missing or invalid field) and was never scored. "
        "A processing failure passed validation but could not be scored or saved. Batch consistency compares "
        "each processed event's score with the stored batch score for the same transaction."
    )

    ui.section("Processing history", "Most recent run first. Times are UTC.")
    hist = pd.DataFrame(
        {
            "Started": [_when(t) for t in ev["started"]],
            "Source": [_source(r) for r in ev["run_id"]],
            "Received": ev["events"],
            "Processed": ev["scored"],
            "Rejected": ev["rejected"],
            "Failures": ev["failed"],
            "Average time": ["—" if pd.isna(x) else f"{x:.0f} ms" for x in ev["mean_latency_ms"]],
            "Batch check": [
                _batch_check(c, d) for c, d in zip(ev["compared"], ev["max_diff_vs_batch"], strict=True)
            ],
        }
    )
    st.dataframe(hist, hide_index=True, width="stretch")

    labels = {
        r.run_id: f"{_when(r.started)} · {_source(r.run_id)} · {_plural(int(r.events), 'event')}"
        for r in ev.itertuples()
    }
    if st.session_state.get(P + "run") not in labels:
        st.session_state[P + "run"] = ev["run_id"].iloc[0]
    run = st.selectbox("Review a run", list(labels), key=P + "run", format_func=labels.get)
    rows = be.event_rows(run)
    bad = rows[rows["status"] != "scored"].copy()
    ok = rows[rows["status"] == "scored"].copy()

    if len(bad):
        reasons = [event_reasons.describe(e, s) for e, s in zip(bad["error"], bad["status"], strict=True)]
        bad["category"] = [r.category if r else "—" for r in reasons]
        bad["explanation"] = [r.explanation if r else "" for r in reasons]
        ui.section(
            "Events that were not processed",
            "Rejected events are never scored. The original event content is not stored, only the reason.",
        )
        summary = bad.groupby(["status", "category"]).size().reset_index(name="n")
        st.markdown(
            " ".join(
                ui.chip(f"{r.category} · {r.n}", "crit" if r.status == "failed" else "warn")
                for r in summary.itertuples()
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.dataframe(
            pd.DataFrame(
                {
                    "#": bad["seq"],
                    "Event reference": bad["event_id"].fillna("unreadable"),
                    "Outcome": bad["status"].map(event_reasons.OUTCOME_LABEL),
                    "Reason": bad["category"],
                    "What it means": bad["explanation"],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={"What it means": st.column_config.TextColumn(width="large")},
        )

    if len(ok):
        c1, c2 = st.columns([1, 1.2], gap="large")
        lat = ok["latency_ms"].dropna()
        with c1:
            ui.section(
                "Processing time per event",
                f"Median {lat.quantile(0.5):.0f} ms · 95th percentile {lat.quantile(0.95):.0f} ms",
            )
            fig = go.Figure(
                go.Histogram(
                    x=lat,
                    nbinsx=30,
                    marker_color=ui.SERIES[0],
                    hovertemplate="%{x} ms: %{y} events<extra></extra>",
                )
            )
            fig.update_layout(
                xaxis_title="Milliseconds (validate, look up history, score, explain, save)",
                yaxis_title="Events",
            )
            st.plotly_chart(ui.style(fig, 280), width="stretch", config=CFG)
        with c2:
            ui.section("Processed events", f"{_plural(len(ok), 'event')} scored in this run.")
            st.dataframe(
                pd.DataFrame(
                    {
                        "#": ok["seq"],
                        "Transaction": ok["transaction_id"].astype("Int64").astype(str),
                        "Risk": [ui.prob(p) for p in ok["fraud_probability"]],
                        "Band": ok["risk_band"].map(ui.BAND_LABELS).fillna("—"),
                        "Time": [f"{x:.0f} ms" for x in ok["latency_ms"]],
                    }
                ),
                hide_index=True,
                width="stretch",
                height=280,
                column_config={"Risk": ui.risk_column()},
            )
    elif not len(bad):
        st.caption("This run has no events.")

    with st.expander("Technical details"):
        st.caption(f"Run ID: {run}")
        if len(bad):
            st.dataframe(
                pd.DataFrame(
                    {"#": bad["seq"], "Event reference": bad["event_id"], "Stored message": bad["error"]}
                ),
                hide_index=True,
                width="stretch",
            )
        st.caption(
            be.term(
                "Replays feed real Kaggle-test transactions in time order through validation, scoring and logging. "
            )
            + "They are historical data replayed, not live traffic. A message broker (such as Kafka) is not part "
            "of this build."
        )


def _schema_tab() -> None:
    ui.section(
        "Data checks",
        be.term("Does the newest data (the Kaggle test file) match the structure the model was trained on?"),
    )
    sc = be.report_json("monitoring/schema_check.json")
    if sc is None:
        ui.note("No monitoring run has been saved yet, so there are no data checks to show.", "warn")
        return
    n_miss, n_new, n_type = (
        len(sc["missing_columns"]),
        len(sc["unexpected_columns"]),
        len(sc["type_mismatches"]),
    )
    if sc["ok"]:
        ui.note(
            "<b>Structure check passed.</b> Every expected column is present, there are no unexpected columns, "
            "and every value can be read as the type used in training.",
            "ok",
        )
    else:
        ui.note(
            f"<b>Structure check failed.</b> {_plural(n_miss, 'missing column')}, "
            f"{_plural(n_new, 'unexpected column')}, {_plural(n_type, 'column')} with unreadable values.",
            "crit",
        )
    ui.metrics(
        [
            ("Missing columns", str(n_miss), "expected but absent"),
            ("Unexpected columns", str(n_new), "present but not expected"),
            ("Type problems", str(n_type), "values unreadable as the training type"),
        ]
    )
    u = pd.DataFrame(sc["unseen_categories"])
    if not len(u):
        return
    u["label"] = [feature_label(c) for c in u["column"]]
    shown = u[u["unseen_share"] >= 0.005].sort_values("unseen_share")
    ui.section(
        "New category values",
        f"Share of values never seen in training, for the {len(shown)} of {len(u)} category fields where "
        "at least 0.5% are new. Amber marks 25% or more.",
    )
    if len(shown):
        fig = go.Figure(
            go.Bar(
                y=shown["label"],
                x=shown["unseen_share"],
                orientation="h",
                marker_color=[ui.WARN if v >= 0.25 else ui.SERIES[0] for v in shown["unseen_share"]],
                customdata=np.c_[shown["values"], shown["column"]],
                hovertemplate="%{y}<br>%{x:.1%} of %{customdata[0]:,} values are new<br>"
                "source column: %{customdata[1]}<extra></extra>",
            )
        )
        fig.update_layout(
            xaxis=dict(tickformat=".0%", range=[0, 1], title="Share of values not seen in training"),
            yaxis=dict(tickfont=dict(size=13, color=ui.TEXT, family=ui.SANS)),
        )
        st.plotly_chart(ui.style(fig, max(240, 30 * len(shown) + 80)), width="stretch", config=CFG)
    st.caption(
        "New values are treated as unknown by the feature pipeline, so the model cannot use what is new about "
        "them. New browser and operating-system versions are expected over time; learning them needs a refit."
    )
    with st.expander("Technical details: every category field checked"):
        st.dataframe(
            u.sort_values("unseen_share", ascending=False)[
                ["label", "column", "unseen_share", "values"]
            ].rename(
                columns={
                    "label": "Field",
                    "column": "Source column",
                    "unseen_share": "New values",
                    "values": "Values checked",
                }
            ),
            hide_index=True,
            width="stretch",
            height=320,
            column_config={
                "New values": st.column_config.NumberColumn(format="percent"),
                "Values checked": st.column_config.NumberColumn(format="localized"),
            },
        )


def render() -> None:
    ctx = be.require(need_store=False)
    if ctx is None:
        return
    ui.restore(P)
    eng, _ = be.engine()
    mon = be.report_json("monitoring/summary.json")
    h = st.columns([3, 1], vertical_alignment="bottom")
    with h[0]:
        ui.page_header(
            "Model Operations",
            "Service health, data drift and prediction stability, from live checks and saved monitoring runs.",
        )
    if h[1].button("Re-check services", icon=":material/network_check:", width="stretch"):
        be.api_health.clear()
        be.clear_caches()
        st.rerun()
    warn = _health(ctx, eng, mon)
    with st.container(border=True):
        ui.section("Monitoring alerts", "From the checks above and the latest monitoring run.")
        _attention(mon, warn)
    names = [
        "Data drift",
        "Missing data",
        "Score stability",
        "Labelled performance",
        "Event processing",
        "Data checks",
    ]
    tabs = st.tabs(names)
    if mon is None:
        for t in tabs[:4] + tabs[5:]:
            with t:
                ui.note("No monitoring run has been saved yet, so there is nothing to show here.", "warn")
    else:
        with tabs[0]:
            _drift_tab(mon)
        with tabs[1]:
            _missing_tab()
        with tabs[2]:
            _scores_tab(mon, ctx)
        with tabs[3]:
            _performance_tab(ctx)
        with tabs[5]:
            _schema_tab()
    with tabs[4]:
        _events_tab()

    with st.expander("System details and monitoring run"):
        c1, c2 = st.columns([1.4, 1], gap="large")
        with c1:
            ui.section("System", "Live checks of this deployment.")
            _system_details(ctx, eng)
        with c2:
            _monitoring_run()
    ui.remember(P)
