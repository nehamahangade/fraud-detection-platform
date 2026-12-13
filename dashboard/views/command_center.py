"""Command Center: alert pressure, risk mix and what needs attention, for the selected scope."""

from __future__ import annotations

import backend as be
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

ALERT_BANDS = ["elevated", "high", "critical"]


def _metrics(ds: pd.DataFrame, ctx, queue: dict) -> dict:
    n = int(ds["n"].sum())
    alerts = int(ds.loc[ds["band"].isin(ALERT_BANDS), "n"].sum())
    hc = int(ds.loc[ds["band"].isin(["high", "critical"]), "n"].sum())
    labelled = int(ds["labelled"].sum())
    fraud = float(ds["fraud"].sum())
    caught = float(ds.loc[ds["band"].isin(ALERT_BANDS), "fraud"].sum())
    days = f"Days {int(ds['day'].min())}–{int(ds['day'].max())}" if n else ""
    mon = (be.report_json("monitoring/summary.json") or {}).get("windows", {}).get(ctx.scope)
    if mon is None:
        model_sub = "no monitoring run for this population"
    elif mon["inputs_by_status"].get("major") or mon["score_drift"]["status"] != "stable":
        model_sub = "drift detected · see Model Operations"
    else:
        model_sub = "inputs and scores stable"
    ui.metrics(
        [
            ("Transactions scored", ui.num(n), days),
            (
                "Fraud detection rate",
                ui.pct(caught / fraud) if labelled and fraud else "Pending",
                f"{int(caught):,} of {int(fraud):,} labelled frauds flagged"
                if labelled and fraud
                else "no fraud labels exist for this period",
            ),
            (
                "High-risk alerts",
                ui.num(hc),
                f"high + critical · {ui.num(alerts)} alerts in all",
            ),
            ("Model status", "Ready", model_sub),
        ]
    )
    return {"n": n, "alerts": alerts, "labelled": labelled, "fraud": fraud}


def _alerts_by_day(ds: pd.DataFrame) -> go.Figure:
    piv = ds[ds["band"].isin(ALERT_BANDS)].pivot_table(index="day", columns="band", values="n", aggfunc="sum")
    piv = piv.reindex(columns=ALERT_BANDS).fillna(0)
    tot = ds.groupby("day")["n"].sum()
    fig = go.Figure()
    for b in ALERT_BANDS:
        fig.add_bar(
            x=piv.index,
            y=piv[b],
            name=ui.BAND_LABELS[b],
            marker=dict(color=ui.BAND_COLORS[b], line=dict(color=ui.PANEL, width=1)),
            customdata=np.c_[tot.reindex(piv.index).to_numpy(), np.full(len(piv), b)],
            hovertemplate="Day %{x}<br>%{fullData.name}: %{y:,} alerts<br>"
            "Scored that day: %{customdata[0]:,}<extra></extra>",
        )
    fig.update_layout(
        barmode="stack", xaxis_title="Day (dataset clock)", yaxis_title="Alerts", clickmode="event+select"
    )
    return ui.style(fig, 340)


def _severity(ds: pd.DataFrame, labelled: bool) -> go.Figure:
    g = ds.groupby("band").agg(n=("n", "sum"), fraud=("fraud", "sum")).reindex(ui.BAND_ORDER).fillna(0)
    share = g["n"] / g["n"].sum()
    text = [f"{int(v):,} · {s:.1%}" for v, s in zip(g["n"], share, strict=True)]
    hover = (
        [
            f"{f / n:.1%} of these were labelled fraud" if n else ""
            for n, f in zip(g["n"], g["fraud"], strict=True)
        ]
        if labelled
        else ["no labels in this period"] * len(g)
    )
    fig = go.Figure(
        go.Bar(
            y=[ui.BAND_LABELS[b] for b in g.index],
            x=g["n"],
            orientation="h",
            marker=dict(color=[ui.BAND_COLORS[b] for b in g.index]),
            text=text,
            textposition="auto",
            insidetextanchor="end",
            insidetextfont=dict(color=ui.BG),
            outsidetextfont=dict(color=ui.TEXT),
            customdata=hover,
            hovertemplate="%{y}: %{x:,}<br>%{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis=dict(title="Transactions"),
        yaxis=dict(autorange="reversed", tickfont=dict(size=13, color=ui.TEXT, family=ui.SANS)),
    )
    return ui.style(fig, 320)


def _score_distribution(scope: str, threshold: float) -> go.Figure | None:
    cols = ("probability", "isFraud") if scope in be.LABELLED else ("probability",)
    snap = be.snapshot(scope, cols)
    if snap is None:
        return None
    bins = np.linspace(0, 1, 51)
    fig = go.Figure()
    groups = (
        [
            ("Not fraud (label)", snap[snap["isFraud"] == 0], ui.SERIES[0]),
            ("Fraud (label)", snap[snap["isFraud"] == 1], ui.SERIES[1]),
        ]
        if "isFraud" in snap
        else [("All scored", snap, ui.SERIES[0])]
    )
    for name, part, color in groups:
        counts, _ = np.histogram(part["probability"], bins=bins)
        share = counts / max(len(part), 1)
        fig.add_scatter(
            x=(bins[:-1] + bins[1:]) / 2,
            y=np.where(share > 0, share, np.nan),
            mode="lines",
            line=dict(color=color, width=2, shape="hvh"),
            name=name,
            customdata=counts,
            hovertemplate=f"{name}<br>score %{{x:.2f}}: %{{customdata:,}} rows (%{{y:.2%}} of group)<extra></extra>",
        )
    for x, label in ((threshold, "review threshold"), (0.5, "high"), (0.8, "critical")):
        fig.add_vline(
            x=x, line=dict(color=ui.MUTED if x != threshold else ui.ACCENT_SOFT, width=1, dash="dot")
        )
        fig.add_annotation(
            x=x,
            y=1,
            yref="paper",
            text=label,
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=dict(size=10, color=ui.MUTED),
        )
    fig.update_layout(
        hovermode="x unified",
        xaxis_title="Calibrated fraud probability",
        yaxis=dict(
            type="log",
            title="Share of group (log scale)",
            tickvals=[1e-4, 1e-3, 1e-2, 1e-1, 1],
            ticktext=["0.01%", "0.1%", "1%", "10%", "100%"],
        ),
    )
    return ui.style(fig, 300)


def _capture(ds: pd.DataFrame) -> pd.DataFrame:
    g = ds.groupby("band").agg(n=("n", "sum"), fraud=("fraud", "sum")).reindex(ui.BAND_ORDER).fillna(0)
    total_f = g["fraud"].sum()
    return pd.DataFrame(
        {
            "Risk band": [ui.BAND_LABELS[b] for b in g.index],
            "Scored": g["n"].astype(int),
            "Labelled fraud": g["fraud"].astype(int),
            "Fraud share in band": 100 * g["fraud"] / g["n"].where(g["n"] > 0),
            "Share of all fraud": 100 * g["fraud"] / total_f if total_f else np.nan,
        }
    )


def render() -> None:
    ctx = be.require()
    if ctx is None:
        return
    ui.page_header(
        "Command Center",
        "The alert load and where to look first. Scores are model estimates that prioritise review, "
        "not findings of fraud.",
        scope=True,
    )
    ds = be.daily_summary(ctx.scope, ctx.version)
    if ds.empty:
        ui.note("No scored transactions in this population yet.", "warn")
        return
    queue = be.case_queue_counts(ctx.scope, ctx.version)
    figures = _metrics(ds, ctx, queue)

    with st.container(border=True):
        ui.section("Alerts by day", "Click a bar to open those alerts in the Transaction Explorer.")
        ev = st.plotly_chart(
            _alerts_by_day(ds),
            width="stretch",
            on_select="rerun",
            key="cc_day_chart",
            selection_mode="points",
            config={"displayModeBar": False},
        )
        pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
        if pts:
            day = int(pts[0]["x"])
            curve = pts[0].get("curve_number", -1)
            band = ALERT_BANDS[curve] if 0 <= curve < len(ALERT_BANDS) else None
            st.session_state.pop("cc_day_chart", None)  # do not re-trigger on the way back
            ui.preset("ex_day", (day, day))
            ui.preset("ex_bands", [band] if band in ALERT_BANDS else ALERT_BANDS)
            ui.preset("ex_page", 1)
            st.session_state["ex_scope_hint"] = ctx.scope
            ui.goto("explorer")

    with st.container(border=True):
        ui.section(
            "Latest high-risk transactions", "Newest high and critical scores. Select one to act on it."
        )
        recent, _ = be.query_transactions(
            be.Filters(scope=ctx.scope, bands=("high", "critical")), "Time", True, 0, 8, ctx.version
        )
        if recent.empty:
            st.caption("No high or critical scores in this population.")
        else:
            view = pd.DataFrame(
                {
                    "Transaction": recent["transaction_id"],
                    "When": [ui.rel_time(x) for x in recent["transaction_dt"]],
                    "Amount": recent["amount"],
                    "Product": recent["product_cd"],
                    "Risk": [ui.prob(x) for x in recent["fraud_probability"]],
                    "Band": [ui.BAND_LABELS[b] for b in recent["risk_band"]],
                    "Case": [be.CASE_LABEL.get(s or "new") for s in recent["case_status"]],
                }
            )
            sel = st.dataframe(
                view,
                hide_index=True,
                width="stretch",
                height=56 + 36 * len(view),
                row_height=36,
                on_select="rerun",
                selection_mode="single-row",
                key="cc_recent",
                column_config={
                    "Amount": st.column_config.NumberColumn(format="$%.2f"),
                    "Risk": ui.risk_column(),
                    "Transaction": st.column_config.NumberColumn(format="%d"),
                },
            )
            rows = sel.selection.rows if sel else []
            if rows:
                r = recent.iloc[rows[0]]
                b1, b2, _ = st.columns([1, 1, 3])
                if b1.button(
                    "Investigate", type="primary", icon=":material/gavel:", key="cc_go_wb", width="stretch"
                ):
                    ui.select_transaction(r["transaction_id"], r["split"])
                    ui.goto("workbench")
                if b2.button(
                    "View details", icon=":material/manage_search:", key="cc_go_ex", width="stretch"
                ):
                    ui.select_transaction(r["transaction_id"], r["split"])
                    ui.preset("ex_search", str(int(r["transaction_id"])))
                    ui.goto("explorer")

    with st.expander("Risk mix and score distribution"):
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            ui.section("Risk band mix", "All scored transactions in this population.")
            st.plotly_chart(
                _severity(ds, figures["labelled"] > 0), width="stretch", config={"displayModeBar": False}
            )
        with c2:
            ui.section(
                "Score distribution",
                "Fraud vs legitimate, by dataset label."
                if ctx.scope in be.LABELLED
                else "Unlabelled period.",
            )
            fig = _score_distribution(ctx.scope, ctx.threshold)
            if fig is None:
                st.caption("The score distribution is not available for this population.")
            else:
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        if figures["labelled"]:
            ui.section("Where the labelled fraud landed", "Evaluation only: labels arrive after the fact.")
            st.dataframe(
                _capture(ds),
                hide_index=True,
                width="stretch",
                column_config={
                    "Scored": st.column_config.NumberColumn(format="localized"),
                    "Labelled fraud": st.column_config.NumberColumn(format="localized"),
                    "Fraud share in band": st.column_config.ProgressColumn(
                        format="%.1f%%", min_value=0, max_value=100
                    ),
                    "Share of all fraud": st.column_config.ProgressColumn(
                        format="%.1f%%", min_value=0, max_value=100
                    ),
                },
            )
