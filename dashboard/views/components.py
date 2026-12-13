"""Pieces shared by the Explorer and the Workbench: the transaction card and its explanation."""

from __future__ import annotations

import backend as be
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import ui

from fraud_detection.data import schema
from fraud_detection.explainability.labels import anonymized_note, reason_label, reason_technical

RAISE = ui.BAND_COLORS["high"]  # coral: pushes the estimate up
LOWER = ui.ACCENT  # teal: pushes it down


def score_block(
    prob: float, band: str, flagged: bool, threshold: float, label: str = "Model risk estimate"
) -> None:
    """The estimate in figures, its band by name, and where it sits on the band scale."""
    color = ui.BAND_COLORS.get(band, ui.TEXT)
    st.markdown(
        f'<div class="fl-score"><div class="l">{ui.esc(label)}</div>'
        f'<div class="row"><span class="p" style="color:{color}">{ui.prob(prob)}</span>{ui.band_badge(band)}</div>'
        f"{ui.risk_scale(prob, threshold)}"
        f"<div class='x'>{'At or above' if flagged else 'Below'} the review threshold ({threshold:.3f})</div></div>",
        unsafe_allow_html=True,
    )


def attributes(rec: dict, full: bool = True) -> None:
    case = rec.get("case_status") or "new"
    rows = [
        ("Amount", ui.esc(ui.money(float(rec["amount"])))),
        ("When", ui.esc(ui.rel_time(rec["transaction_dt"]))),
        ("Product code", ui.esc(rec.get("product_cd") or "—")),
        ("Card", ui.esc(f"{rec.get('card4') or '—'} · {rec.get('card6') or '—'}")),
        ("Device", ui.esc(rec.get("device_type") or "not recorded")),
    ]
    if full:
        rows += [
            ("Purchaser email", ui.esc(rec.get("p_emaildomain") or "missing")),
            ("Identity record", "present" if rec.get("has_identity") else "absent"),
            ("Population", ui.esc(be.SCOPES.get(rec["split"], (rec["split"],))[0])),
        ]
    rows.append(("Case status", ui.status_badge(case, be.CASE_LABEL.get(case, case))))
    if rec.get("analyst_decision"):
        rows.append(("Analyst decision", ui.esc(be.DECISION_LABEL[rec["analyst_decision"]])))
    ui.kv(rows)


def reasons(resp: dict, limit: int | None = None) -> None:
    """Evidence rows: direction glyph, input and value, strength, and SHAP push drawn to scale."""
    rs = resp["reasons"][:limit] if limit else resp["reasons"]
    if not rs:
        return
    top = max(abs(r["shap_log_odds"]) for r in resp["reasons"]) or 1.0
    rows = []
    for r in rs:
        up = r["direction"] == "increases_risk"
        c = RAISE if up else LOWER
        w = 100 * abs(r["shap_log_odds"]) / top
        tech = reason_technical(r["feature"])
        tip = f"Original input: {tech}. {r['description']}." + (
            f" {anonymized_note(r['feature'])}" if anonymized_note(r["feature"]) else ""
        )
        rows.append(
            f'<div class="fl-reason"><span class="g" style="color:{c}">{"▲" if up else "▼"}</span>'
            f'<span title="{ui.esc(tip)}"><b>{ui.esc(reason_label(r["feature"]))}</b> = {ui.esc(r["value"])}<br>'
            f"<span class='sub'>{'Raises' if up else 'Lowers'} the estimate · {ui.esc(r['strength'])} · "
            f"<span class='fl-mono'>{ui.esc(tech)}</span></span></span>"
            f'<span class="w">{r["shap_log_odds"]:+.2f}<div class="bar" style="width:{w:.0f}%;background:{c}"></div>'
            "</span></div>"
        )
    st.markdown(f"<div>{''.join(rows)}</div>", unsafe_allow_html=True)


def _short(text: str, width: int = 40) -> str:
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


def waterfall(resp: dict, height: int = 380) -> go.Figure:
    """Base log-odds -> listed reasons -> all other inputs -> model output (exact SHAP additivity)."""
    rs = resp["reasons"]
    full = (
        ["Average transaction (model baseline)"]
        + [
            f"{reason_label(r['feature'])} = {r['value']}<br>input: {reason_technical(r['feature'])}"
            for r in rs
        ]
        + ["All other inputs combined", "This transaction (model output)"]
    )
    short = ["Average transaction"] + [_short(reason_label(r["feature"])) for r in rs]
    short += ["All other inputs combined", "This transaction"]
    vals = [resp["base_log_odds"]] + [r["shap_log_odds"] for r in rs] + [resp["other_inputs_log_odds"], 0]
    measure = ["absolute"] + ["relative"] * (len(rs) + 1) + ["total"]
    text = [f"{vals[0]:.2f}"] + [f"{v:+.2f}" for v in vals[1:-1]] + [f"{resp['model_log_odds']:.2f}"]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=short,
            x=vals,
            measure=measure,
            increasing=dict(marker=dict(color=RAISE)),
            decreasing=dict(marker=dict(color=LOWER)),
            totals=dict(marker=dict(color=ui.FAINT)),
            connector=dict(line=dict(color=ui.FAINT, width=1, dash="dot")),
            text=text,
            textposition="auto",  # inside long bars, so labels never run into the axis text
            textangle=0,  # never rotated; short bars get the label outside
            cliponaxis=False,
            customdata=full,
            hovertemplate="%{customdata}<br>%{text} log-odds<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis=dict(
            autorange="reversed", tickfont=dict(size=13, color=ui.TEXT, family=ui.SANS), automargin=True
        ),
        xaxis_title="Effect on the model score (log-odds)",
        showlegend=False,
        margin=dict(l=24, r=50, t=20, b=10),
    )
    return ui.style(fig, max(height, 38 * len(short) + 70))


def consistency_line(resp: dict, rec: dict, source: str) -> None:
    """One quiet line: the transaction was re-scored now and matches the stored score (or not)."""
    stored = float(rec["fraud_probability"])
    diff = abs(stored - float(resp["fraud_probability"]))
    if diff < 1e-6:
        st.caption(
            f"Checked just now: a fresh score ({_source_name(source)}) matches the stored score exactly."
        )
    else:
        ui.note(
            f"<b>A fresh score differs from the stored one.</b> Now {ui.prob(resp['fraud_probability'])}, "
            f"stored {ui.prob(stored)}, a difference of {diff:.2e}. The card's earlier transactions in the "
            "store have probably changed since it was scored.",
            "warn",
        )


def _source_name(source: str) -> str:
    return "scoring API" if str(source).upper() == "API" else "in-process scorer"


def explain(rec: dict) -> tuple[dict | None, str]:
    """Score + explain one stored transaction (API when up, else the same scorer in-process)."""
    ex = be.explain(int(rec["transaction_id"]), rec["split"])
    if not ex["ok"]:
        ui.note(f"<b>Explanation unavailable.</b> {ui.esc(ex['error'])}", "warn")
        return None, ""
    return ex["response"], ex["source"]


def full_explanation(resp: dict, rec: dict, source: str, height: int = 380) -> None:
    """The complete SHAP view: waterfall, every listed reason, plain-language summary, provenance."""
    st.plotly_chart(waterfall(resp, height), width="stretch", config={"displayModeBar": False})
    st.caption(
        "Each bar is one input's contribution (SHAP). Together they add up exactly from the average "
        "transaction to this one, on the model's internal log-odds scale; calibration then turns the "
        "total into the probability shown."
    )
    st.markdown(ui.narrative_md(be.narrative(resp)))
    st.caption(
        f"Scored by the {_source_name(source)}; {int(resp.get('history_rows_used', 0)):,} earlier "
        "transactions on the same card informed the history features."
    )


def raw_fields(rec: dict) -> None:
    """Every non-missing input of the transaction, grouped by family (masked names kept as is)."""
    raw = be.raw_row(int(rec["transaction_id"]), rec["split"])
    if raw is None:
        st.caption("The full record is not stored for this population.")
        return
    fams = {
        "Transaction": [
            schema.AMOUNT_COL,
            "ProductCD",
            *schema.CARD_COLS,
            *schema.ADDR_COLS,
            *schema.DIST_COLS,
            *schema.EMAIL_COLS,
        ],
        "Counts C1–C14 (masked)": schema.C_COLS,
        "Time deltas D1–D15 (masked)": schema.D_COLS,
        "Match flags M1–M9 (masked)": schema.M_COLS,
        "Identity id_01–id_38 + device": [*schema.IDENTITY_ID_COLS, "DeviceType", "DeviceInfo"],
        "Vesta features V1–V339 (masked)": schema.V_COLS,
    }
    tabs = st.tabs(list(fams))
    for tab, cols in zip(tabs, fams.values(), strict=True):
        with tab:
            vals = [(c, raw.get(c)) for c in cols]
            present = [
                (c, v) for c, v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))
            ]
            st.caption(
                f"{len(present)} of {len(cols)} fields present; the rest are missing in the source data."
            )
            if present:
                st.dataframe(
                    {"Field": [c for c, _ in present], "Value": [str(v) for _, v in present]},
                    hide_index=True,
                    width="stretch",
                    height=min(36 * (len(present) + 1), 320),
                )
