"""Fraud Intelligence: where fraud concentrates in the labelled data, with filters.

Rates are computed live from the labelled training file (all three time windows) with 95% Wilson
intervals; the missingness view comes from the saved EDA outputs and the risk indicators from
the saved SHAP outputs. Every pattern here is an association. Product codes, M flags and many
fields are masked by the data provider, and several fields proxy for each other (identity
presence, device fields and amount precision all shift with product).
"""

from __future__ import annotations

import backend as be
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

from fraud_detection.analysis.stats import rate_table
from fraud_detection.explainability.labels import feature_label

P = "in_"
WINDOWS = {
    "train": "Train (days 1–120)",
    "validation": "Validation (120–152)",
    "holdout": "Holdout (152–182)",
}
DIMENSIONS = {
    "ProductCD": "Product code (masked)",
    "card4": "Card network",
    "card6": "Card type",
    "P_emaildomain": "Purchaser email domain",
    "R_emaildomain": "Recipient email domain",
    "DeviceType": "Device type",
    "browser_family": "Browser family (from id_31)",
    "os_family": "Operating system family (from id_30)",
    "device_family": "Device family (from DeviceInfo)",
    "has_identity": "Identity record",
}
IDENTITY_DIMS = ("DeviceType", "browser_family", "os_family", "device_family", "has_identity")
CFG = {"displayModeBar": False}


#: Display names for the placeholder groups produced by the rate tables.
GROUP_NAMES = {"<missing>": "Not recorded", "<other>": "Other (small groups)", "nan": "Not recorded"}


def _display_groups(values: pd.Series) -> pd.Series:
    return values.astype(str).replace(GROUP_NAMES)


def _rate_fig(
    t: pd.DataFrame, key: str, base: float, horizontal: bool = True, height: int = 340
) -> go.Figure:
    t = t.copy()
    t[key] = _display_groups(t[key])
    err_lo = (t["rate"] - t["ci_low"]).to_numpy()
    err_hi = (t["ci_high"] - t["rate"]).to_numpy()
    hover = (
        "%{customdata[0]}<br>fraud rate %{customdata[1]:.2%} (95% CI %{customdata[2]:.2%}–%{customdata[3]:.2%})"
        "<br>%{customdata[4]:,} transactions · %{customdata[5]:,} fraud<extra></extra>"
    )
    cd = np.c_[t[key].to_numpy(dtype=object), t["rate"], t["ci_low"], t["ci_high"], t["n"], t["positives"]]
    err = dict(type="data", array=err_hi, arrayminus=err_lo, color=ui.MUTED, thickness=1, width=3)
    if horizontal:
        bar = go.Bar(
            y=t[key],
            x=t["rate"],
            orientation="h",
            marker_color=ui.SERIES[0],
            customdata=cd,
            error_x=err,
            hovertemplate=hover,
        )
    else:
        bar = go.Bar(
            x=t[key], y=t["rate"], marker_color=ui.SERIES[0], customdata=cd, error_y=err, hovertemplate=hover
        )
    fig = go.Figure(bar)
    line = dict(color=ui.ACCENT_SOFT, dash="dot", width=1)
    if horizontal:
        fig.add_vline(x=base, line=line)
        fig.update_layout(
            yaxis=dict(
                autorange="reversed", type="category", tickfont=dict(size=13, color=ui.TEXT, family=ui.SANS)
            ),
            xaxis=dict(tickformat=".0%", title="Fraud rate"),
        )
    else:
        fig.add_hline(y=base, line=line)
        fig.update_layout(
            yaxis=dict(tickformat=".0%", title="Fraud rate"),
            xaxis=dict(type="category", tickfont=dict(size=12, color=ui.TEXT, family=ui.SANS)),
        )
    fig.add_annotation(
        text=f"dotted line: overall {base:.2%}",
        x=1,
        y=1.07,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=12, color=ui.ACCENT_SOFT),
        xanchor="right",
    )
    return ui.style(fig, height)


def _filter_bar(df: pd.DataFrame) -> pd.DataFrame:
    ss = st.session_state
    ss.setdefault(P + "windows", list(WINDOWS))
    ss.setdefault(P + "products", [])
    amax = float(np.ceil(df["TransactionAmt"].quantile(0.999)))
    ss.setdefault(P + "amt", (0.0, amax))

    def _clear():
        for k in [k for k in ss if k.startswith(P) or k.startswith("_keep_" + P)]:
            del ss[k]

    active = sum(
        [
            set(ss[P + "windows"]) != set(WINDOWS) and bool(ss[P + "windows"]),
            bool(ss[P + "products"]),
            tuple(ss[P + "amt"]) != (0.0, amax),
        ]
    )
    with st.expander("Filters" + (f" · {active} active" if active else " · all labelled data")):
        c = st.columns([1.6, 1.1, 1.7, 0.6], vertical_alignment="bottom")
        c[0].multiselect(
            "Time windows",
            list(WINDOWS),
            key=P + "windows",
            format_func=WINDOWS.get,
            placeholder="All windows",
        )
        c[1].multiselect(
            "Product code",
            sorted(df["ProductCD"].dropna().unique()),
            key=P + "products",
            placeholder="All products",
        )
        c[2].slider("Amount ($, up to the 99.9th percentile)", 0.0, amax, key=P + "amt", step=5.0)
        c[3].button("Reset", on_click=_clear, icon=":material/filter_alt_off:", width="stretch")
    m = pd.Series(True, index=df.index)
    if ss[P + "windows"]:
        m &= df["window"].isin(ss[P + "windows"])
    if ss[P + "products"]:
        m &= df["ProductCD"].isin(ss[P + "products"])
    a0, a1 = ss[P + "amt"]
    m &= df["TransactionAmt"] >= a0
    if a1 < amax:
        m &= df["TransactionAmt"] <= a1
    return df[m]


def _category_tab(d: pd.DataFrame, base: float) -> None:
    ss = st.session_state
    ss.setdefault(P + "dim", "ProductCD")
    ss.setdefault(P + "min_n", 500)
    ss.setdefault(P + "order", "Fraud rate")
    c = st.columns([1.4, 1, 1], vertical_alignment="bottom")
    c[0].selectbox("Group by", list(DIMENSIONS), key=P + "dim", format_func=DIMENSIONS.get)
    c[1].number_input(
        "Smallest group shown",
        50,
        20000,
        key=P + "min_n",
        step=50,
        help="Groups with fewer transactions are combined into 'Other (small groups)'.",
    )
    c[2].segmented_control("Order by", ["Fraud rate", "Volume"], key=P + "order")
    dim = ss[P + "dim"]
    t = rate_table(d, dim, min_count=int(ss[P + "min_n"]), top_n=18)
    order = "n" if ss.get(P + "order") == "Volume" else "rate"
    t = t.sort_values(order, ascending=False)
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1:
        st.plotly_chart(
            _rate_fig(t, dim, base, height=max(300, 28 * len(t) + 90)), width="stretch", config=CFG
        )
    with c2:
        st.dataframe(
            t[[dim, "n", "positives", "rate", "share_of_rows"]]
            .assign(**{dim: _display_groups(t[dim])})
            .rename(
                columns={
                    dim: DIMENSIONS[dim],
                    "n": "Transactions",
                    "positives": "Fraud",
                    "rate": "Fraud rate",
                    "share_of_rows": "Share of rows",
                }
            ),
            hide_index=True,
            width="stretch",
            height=min(38 + 35 * len(t), 560),
            column_config={
                "Transactions": st.column_config.NumberColumn(format="localized"),
                "Fraud": st.column_config.NumberColumn(format="localized"),
                "Fraud rate": st.column_config.NumberColumn(format="percent"),
                "Share of rows": st.column_config.NumberColumn(format="percent"),
            },
        )
    if dim in IDENTITY_DIMS:
        ident = (d["has_identity"] == "identity record").mean()
        by_prod = d.groupby("ProductCD")["has_identity"].apply(lambda s: (s == "identity record").mean())
        ui.note(
            f"Device and browser fields come from the identity table, present for <b>{ident:.0%}</b> of this "
            f"selection and unevenly by product ({', '.join(f'{k} {v:.0%}' for k, v in by_prod.items())}). Their "
            "rates mix device effects with product effects; compare within one product using the filter above.",
            "warn",
        )
    elif dim == "ProductCD":
        pr = rate_table(d, "ProductCD").sort_values("rate")
        big = pr.sort_values("n").iloc[-1]
        ui.note(
            f"Product codes are masked. Highest rate: <b>{pr.iloc[-1]['ProductCD']}</b> ({pr.iloc[-1]['rate']:.1%}); "
            f"lowest: <b>{pr.iloc[0]['ProductCD']}</b> ({pr.iloc[0]['rate']:.1%}). <b>{big['ProductCD']}</b> carries "
            f"{big['share_of_rows']:.0%} of volume. Identity, device and amount-precision fields all shift with "
            "product, so product is a confounder for most other segments."
        )


def _weekly_fig(d: pd.DataFrame) -> go.Figure:
    w = rate_table(d, "week")
    fig = go.Figure()
    fig.add_scatter(
        x=np.r_[w["week"], w["week"][::-1]],
        y=np.r_[w["ci_high"], w["ci_low"][::-1]],
        fill="toself",
        fillcolor="rgba(46,168,152,0.16)",
        line=dict(width=0),
        hoverinfo="skip",
        showlegend=False,
    )
    fig.add_scatter(
        x=w["week"],
        y=w["rate"],
        mode="lines+markers",
        line=dict(color=ui.SERIES[0], width=2),
        marker=dict(size=8, line=dict(color=ui.PANEL, width=2)),
        customdata=np.c_[w["n"], w["positives"]],
        showlegend=False,
        hovertemplate="Week %{x}: %{y:.2%}<br>%{customdata[0]:,} rows · %{customdata[1]:,} fraud<extra></extra>",
    )
    for day, lbl, shift in ((120, "validation", 0), (152, "holdout", -16)):
        fig.add_vline(x=day / 7, line=dict(color=ui.FAINT, dash="dot", width=1))
        fig.add_annotation(
            x=day / 7,
            y=1,
            yref="paper",
            yshift=shift,  # staggered so the two labels never overlap on narrow screens
            text=lbl,
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=dict(size=12, color=ui.MUTED),
        )
    fig.update_layout(xaxis_title="Week (dataset clock)", yaxis=dict(tickformat=".1%", title="Fraud rate"))
    return ui.style(fig, 340)


def _amount_deciles(d: pd.DataFrame, base: float) -> go.Figure:
    cut = pd.qcut(d["TransactionAmt"], 10, duplicates="drop")
    t = rate_table(d.assign(amount_bin=cut.astype(str)), "amount_bin")
    t["_o"] = [float(s.split(",")[0].strip("([")) for s in t["amount_bin"]]
    t = t.sort_values("_o")
    t["amount_bin"] = [
        f"${float(a.split(',')[0].strip('([')):,.0f}–{float(a.split(',')[1].strip(' ])')):,.0f}"
        for a in t["amount_bin"]
    ]
    fig = _rate_fig(t, "amount_bin", base, horizontal=False, height=340)
    fig.update_layout(xaxis_title="Amount band (deciles of the selection)")
    return fig


def _hour_tab(d: pd.DataFrame, base: float) -> None:
    ui.section("Fraud rate by hour of the dataset clock", "Hour 0 is an unknown local time, not midnight.")
    h = rate_table(d, "rel_hour")
    st.plotly_chart(_rate_fig(h, "rel_hour", base, horizontal=False, height=320), width="stretch", config=CFG)
    r = np.corrcoef(h["n"], h["rate"])[0, 1] if len(h) > 2 else np.nan
    quiet, busy = h.sort_values("n").iloc[0], h.sort_values("n").iloc[-1]
    st.caption(
        f"Quietest hour {int(quiet['rel_hour'])}: {int(quiet['n']):,} transactions at {quiet['rate']:.1%}; busiest "
        f"hour {int(busy['rel_hour'])}: {int(busy['n']):,} at {busy['rate']:.1%}. Correlation between hourly "
        f"volume and fraud rate: {r:+.2f}."
    )


def _amount_tab(d: pd.DataFrame, base: float) -> None:
    ui.section("Amount distribution by label", "Share of each class per amount bin.")
    bins = np.logspace(-0.5, 4, 46)
    fig = go.Figure()
    for lbl, name, color in ((0, "Not fraud", ui.SERIES[0]), (1, "Fraud", ui.SERIES[1])):
        v = d.loc[d["isFraud"] == lbl, "TransactionAmt"]
        cnt, _ = np.histogram(v, bins=bins)
        fig.add_scatter(
            x=np.sqrt(bins[:-1] * bins[1:]),
            y=cnt / max(len(v), 1),
            mode="lines",
            name=name,
            line=dict(color=color, width=2, shape="hvh"),
            hovertemplate=f"{name}<br>$%{{x:,.0f}}: %{{y:.2%}}<extra></extra>",
        )
    fig.update_layout(
        xaxis=dict(type="log", title="Amount ($, log scale)"),
        yaxis=dict(tickformat=".0%"),
        hovermode="x unified",
    )
    st.plotly_chart(ui.style(fig, 320), width="stretch", config=CFG)
    frac = np.abs(
        np.round(d["TransactionAmt"].astype("float64") * 100) - d["TransactionAmt"].astype("float64") * 100
    )
    many = frac > 1e-3
    if many.any():
        sub = d[many]
        c_share = (sub["ProductCD"] == "C").mean()
        st.caption(
            f"Amounts with more than two decimals (typical of a currency conversion) have a fraud rate of "
            f"{sub['isFraud'].mean():.1%} against {base:.1%} overall ({len(sub):,} transactions); {c_share:.0%} "
            "of them are product C, so this largely restates the product effect."
        )


def _missing_tab() -> None:
    c1, c2 = st.columns([1.3, 1], gap="medium")
    with c1:
        ui.section("Missing share by field family, per week", "saved EDA output, whole labelled file")
        mw = be.report_csv("eda/missingness_by_family_by_week.csv")
        if mw is None:
            ui.note("EDA output missing (run the EDA pipeline).", "warn")
        else:
            fams = list(mw["feature_group"].unique())
            st.session_state.setdefault(
                P + "fams", [f for f in ("timedelta", "vesta", "identity", "match") if f in fams] or fams[:4]
            )
            sel = st.multiselect("Families (up to four)", fams, key=P + "fams", max_selections=4)
            fig = go.Figure()
            for i, fam in enumerate(sel):
                part = mw[mw["feature_group"] == fam]
                fig.add_scatter(
                    x=part["week"],
                    y=part["pct_missing"] / 100,
                    mode="lines",
                    name=fam,
                    line=dict(color=ui.SERIES[i], width=2),
                    hovertemplate=f"{fam}<br>week %{{x}}: %{{y:.1%}} missing<extra></extra>",
                )
            fig.update_layout(yaxis=dict(tickformat=".0%", title="Missing share"), xaxis_title="Week")
            st.plotly_chart(ui.style(fig, 320), width="stretch", config=CFG)
    with c2:
        ui.section("Missing vs present", "fraud rate when a field is missing ÷ when present")
        mv = be.report_csv("eda/fraud_rate_missing_vs_present.csv")
        if mv is not None:
            mv = mv[(mv["pct_missing"] > 1) & (mv["pct_missing"] < 99)].copy()
            mv["abs_log"] = np.log(mv["rate_ratio_missing_vs_present"]).abs()
            top = mv.sort_values("abs_log", ascending=False).head(14)
            fig = go.Figure(
                go.Bar(
                    y=top["column"],
                    x=top["rate_ratio_missing_vs_present"],
                    orientation="h",
                    marker_color=ui.SERIES[0],
                    customdata=np.c_[
                        top["pct_missing"], top["fraud_rate_when_missing"], top["fraud_rate_when_present"]
                    ],
                    hovertemplate="%{y}: ratio %{x:.2f}<br>missing in %{customdata[0]:.1f}% of rows<br>"
                    "fraud rate missing %{customdata[1]:.2%} vs present %{customdata[2]:.2%}<extra></extra>",
                )
            )
            fig.add_vline(x=1, line=dict(color=ui.ACCENT_SOFT, dash="dot", width=1))
            fig.update_layout(
                xaxis=dict(type="log", title="Ratio (log scale; 1 = no difference)"),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(ui.style(fig, 360), width="stretch", config=CFG)
    xs = be.report_json("explainability/summary.json") or {}
    share = xs.get("share_of_attribution_on_missing_values")
    ui.note(
        "Missingness follows the data provider's collection process (which fields exist for which product and "
        "period), so it can be predictive without describing behaviour. The model keeps missing values as missing "
        "and adds block indicators"
        + (f"; {share:.1%} of its total attribution falls on missing values." if share is not None else ".")
    )


def _indicators_tab() -> None:
    c1, c2 = st.columns([1, 1.2], gap="medium")
    fam = be.report_csv("explainability/family_importance.csv")
    gi = be.report_csv("explainability/global_importance.csv")
    with c1:
        ui.section(
            "What the model leans on, by field family", "share of mean |SHAP|, 20,000-row holdout sample"
        )
        if fam is None:
            ui.note("Model explanation results are not available in this deployment.", "warn")
        else:
            name_col, share_col = fam.columns[0], ("share" if "share" in fam.columns else fam.columns[-1])
            f = fam.sort_values(share_col).tail(12)
            fig = go.Figure(
                go.Bar(
                    y=f[name_col],
                    x=f[share_col],
                    orientation="h",
                    marker_color=ui.SERIES[0],
                    hovertemplate="%{y}: %{x:.1%} of attribution<extra></extra>",
                )
            )
            fig.update_layout(xaxis=dict(tickformat=".0%"))
            st.plotly_chart(ui.style(fig, 380), width="stretch", config=CFG)
    with c2:
        ui.section("Strongest single indicators", "top inputs by mean |SHAP| and their push when missing")
        if gi is not None:
            t = gi.head(15)[["feature", "mean_abs_shap", "missing_rate", "mean_shap_when_missing"]].copy()
            t.insert(0, "label", [feature_label(f) for f in t["feature"]])
            st.dataframe(
                t.rename(
                    columns={
                        "label": "Input",
                        "feature": "Model input",
                        "mean_abs_shap": "Mean |SHAP|",
                        "missing_rate": "Missing",
                        "mean_shap_when_missing": "Push when missing",
                    }
                ),
                hide_index=True,
                width="stretch",
                height=38 + 35 * len(t),
                column_config={
                    "Mean |SHAP|": st.column_config.ProgressColumn(
                        format="%.3f", min_value=0, max_value=float(t["mean_abs_shap"].max())
                    ),
                    "Missing": st.column_config.NumberColumn(format="percent"),
                    "Push when missing": st.column_config.NumberColumn(format="%+.3f"),
                },
            )
    xs = be.report_json("explainability/summary.json") or {}
    pairs = xs.get("top20_correlated_pairs")
    ui.note(
        "These are associations the model learned, not causes. Correlated inputs share credit"
        + (f" ({pairs} pairs among the top 20 inputs are strongly correlated)" if pairs is not None else "")
        + ", so a single input's rank is less stable than its family's."
    )


PATTERNS = {"card6": "Card type", "card4": "Card network", "DeviceType": "Device type"}


def render() -> None:
    ui.restore(P)
    ui.page_header(
        "Fraud Intelligence",
        be.term(
            "Where fraud concentrates in the labelled IEEE-CIS data. Patterns are associations, not causes."
        ),
    )
    df = be.labelled_frame()
    if df is None:
        lab = (
            " The Model Lab still reports the saved evaluation results."
            if be.report_json("model/summary.json")
            else ""
        )
        ui.note(
            "The labelled transaction data is not available in this deployment, so fraud patterns cannot be "
            "shown here." + lab,
            "crit",
        )
        return
    d = _filter_bar(df)
    if d.empty or d["isFraud"].sum() == 0:
        ui.note("No labelled fraud in this selection; widen the filters.", "warn")
        ui.remember(P)
        return
    base = float(d["isFraud"].mean())
    lo, hi = be.wilson(d["isFraud"].sum(), len(d))
    ui.metrics(
        [
            ("Transactions", ui.num(len(d)), f"Days {int(d['day'].min())}–{int(d['day'].max())}"),
            ("Fraud rate", ui.pct(base, 2), f"95% interval {lo:.2%}–{hi:.2%}"),
            ("Labelled fraud", ui.num(int(d["isFraud"].sum())), "dataset label"),
            (
                "Median fraud amount",
                ui.money(float(d.loc[d["isFraud"] == 1, "TransactionAmt"].median())),
                "all transactions: " + ui.money(float(d["TransactionAmt"].median())),
            ),
        ]
    )

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        ui.section("Fraud trend over time", "Weekly fraud rate; the band is the 95% interval.")
        st.plotly_chart(_weekly_fig(d), width="stretch", config=CFG)
    with c2, st.container(border=True):
        ui.section("Fraud by product", be.term("Product codes are masked by the data provider."))
        t = rate_table(d, "ProductCD").sort_values("rate", ascending=False)
        st.plotly_chart(_rate_fig(t, "ProductCD", base, height=340), width="stretch", config=CFG)

    c3, c4 = st.columns(2, gap="large")
    with c3, st.container(border=True):
        ui.section("Transaction amount patterns", "Fraud rate by amount band.")
        st.plotly_chart(_amount_deciles(d, base), width="stretch", config=CFG)
    with c4, st.container(border=True):
        ui.section("Card and device patterns", "Fraud rate by group (groups of 500 or more transactions).")
        st.session_state.setdefault(P + "pattern", "card6")
        dim = (
            st.segmented_control(
                "Pattern",
                list(PATTERNS),
                key=P + "pattern",
                format_func=PATTERNS.get,
                label_visibility="collapsed",
            )
            or "card6"
        )
        t = rate_table(d, dim, min_count=500, top_n=8)
        t = t[t["n"] >= 500].sort_values("rate", ascending=False)
        st.plotly_chart(_rate_fig(t, dim, base, height=290), width="stretch", config=CFG)
    st.caption(
        "Bars show the fraud rate with its 95% interval; the dotted line is the overall rate of this selection. "
        "Device fields exist only where an identity record does, which varies by product."
    )

    with st.expander(
        "More analysis: any segment, hour of day, amount distribution, missing data, model indicators"
    ):
        tabs = st.tabs(
            ["Any segment", "Hour of day", "Amount distribution", "Missing data", "Model indicators"]
        )
        with tabs[0]:
            _category_tab(d, base)
        with tabs[1]:
            _hour_tab(d, base)
        with tabs[2]:
            _amount_tab(d, base)
        with tabs[3]:
            _missing_tab()
        with tabs[4]:
            _indicators_tab()
    ui.remember(P)
