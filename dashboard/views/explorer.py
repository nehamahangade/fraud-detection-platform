"""Transaction Explorer: search, filter, sort and page through scored transactions; inspect one."""

from __future__ import annotations

import math

import backend as be
import pandas as pd
import streamlit as st
import ui
from views import components as cp

P = "ex_"
DEVICES = ["desktop", "mobile", "unknown"]
LABEL_OPTIONS = {"any": "Any", "fraud": "Fraud (dataset label)", "legit": "Not fraud (dataset label)"}


def _reset() -> None:
    for k in [k for k in st.session_state if k.startswith(P) or k.startswith("_keep_" + P)]:
        del st.session_state[k]


def _filters(ctx, facets: dict) -> be.Filters | None:
    ss = st.session_state
    ss.setdefault(P + "bands", [])
    ss.setdefault(P + "products", [])
    ss.setdefault(P + "devices", [])
    ss.setdefault(P + "label", "any")
    ss.setdefault(P + "flagged", False)
    ss.setdefault(P + "search", "")
    lo, hi = facets["day_min"], facets["day_max"]
    day = ss.get(P + "day", (lo, hi))
    ss[P + "day"] = (max(lo, min(day[0], hi)), min(hi, max(day[1], lo)))  # clamp to this scope
    amax = float(math.ceil(facets["amount_max"]))
    ss.setdefault(P + "amt", (0.0, amax))
    a = ss[P + "amt"]
    ss[P + "amt"] = (max(0.0, min(a[0], amax)), min(amax, max(a[1], 0.0)))

    active = sum(
        [
            bool(ss[P + "devices"]),
            ss[P + "label"] != "any",
            tuple(ss[P + "day"]) != (lo, hi),
            tuple(ss[P + "amt"]) != (0.0, amax),
        ]
    )
    with st.container(border=True):
        st.text_input(
            "Search by Transaction ID",
            key=P + "search",
            placeholder="Enter a Transaction ID",
            icon=":material/search:",
            help="Searches every scored population, not only the one selected above.",
        )
        c = st.columns([1.3, 1.3, 0.8], gap="medium", vertical_alignment="bottom")
        c[0].multiselect(
            "Risk band",
            ui.BAND_ORDER,
            key=P + "bands",
            format_func=ui.BAND_LABELS.get,
            placeholder="All bands",
        )
        c[1].multiselect("Product", facets["products"], key=P + "products", placeholder="All products")
        c[2].toggle(
            "Alerts only", key=P + "flagged", help="Only transactions at or above the review threshold."
        )
        with st.expander("More filters" + (f" · {active} active" if active else "")):
            m = st.columns(2, gap="large")
            m[0].multiselect("Device type", DEVICES, key=P + "devices", placeholder="All devices")
            if ctx.scope in be.LABELLED:
                m[1].selectbox(
                    "Dataset label", list(LABEL_OPTIONS), key=P + "label", format_func=LABEL_OPTIONS.get
                )
            else:
                m[1].selectbox(
                    "Dataset label",
                    ["any"],
                    key=P + "label",
                    format_func=lambda _: "None in this period",
                    disabled=True,
                )
            m[0].slider("Day range (dataset clock)", lo, hi, key=P + "day")
            m[1].slider("Amount ($)", 0.0, amax, key=P + "amt", step=1.0)
            st.button("Clear all filters", icon=":material/filter_alt_off:", on_click=_reset)

    q = ss[P + "search"].strip()
    if q:
        if not q.isdigit():
            ui.note("Transaction IDs are whole numbers.", "warn")
            return None
        return be.Filters(scope=ctx.scope, transaction_id=int(q))
    a0, a1 = ss[P + "amt"]
    return be.Filters(
        scope=ctx.scope,
        bands=tuple(ss[P + "bands"]),
        flagged_only=ss[P + "flagged"],
        amount_min=a0 if a0 > 0 else None,
        amount_max=a1 if a1 < amax else None,
        products=tuple(ss[P + "products"]),
        devices=tuple(ss[P + "devices"]),
        day_min=ss[P + "day"][0],
        day_max=ss[P + "day"][1],
        label=ss[P + "label"] if ctx.scope in be.LABELLED else "any",
    )


def _table(df: pd.DataFrame):
    view = pd.DataFrame(
        {
            "Transaction": df["transaction_id"],
            "When": [ui.rel_time(x) for x in df["transaction_dt"]],
            "Amount": df["amount"],
            "Product": df["product_cd"],
            "Risk": [ui.prob(x) for x in df["fraud_probability"]],
            "Band": [ui.BAND_LABELS[b] for b in df["risk_band"]],
            "Case": [be.CASE_LABEL.get(s or "new") for s in df["case_status"]],
        }
    )
    return st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        height=min(56 + 36 * len(view), 600),
        row_height=36,
        on_select="rerun",
        selection_mode="single-row",
        key="tbl_explorer",
        column_config={
            "Transaction": st.column_config.NumberColumn(format="%d"),
            "Amount": st.column_config.NumberColumn(format="$%.2f"),
            "Risk": ui.risk_column(),
        },
    )


def _detail(ctx) -> None:
    tid = st.session_state.get("tid")
    rec = be.transaction_record(tid, ctx.version) if tid else None
    if rec is None:
        ui.section("Transaction detail")
        st.caption(
            "Select a row, or search for an ID, to see the model's estimate and the reasons behind it."
        )
        return
    ui.section(f"Transaction {int(rec['transaction_id'])}")
    cp.score_block(rec["fraud_probability"], rec["risk_band"], rec["is_flagged"], ctx.threshold)
    st.write("")
    cp.attributes(rec, full=False)
    st.write("")
    ui.section("Top reasons", "What moved this estimate most (SHAP).")
    resp, source = cp.explain(rec)
    if resp is not None:
        cp.reasons(resp, limit=4)
        cp.consistency_line(resp, rec, source)
    if st.button("Open in Investigation Workbench", type="primary", icon=":material/gavel:", width="stretch"):
        ui.goto("workbench")
    if resp is not None:
        with st.expander("Full explanation"):
            cp.full_explanation(resp, rec, source, 360)
    with st.expander("All transaction details"):
        cp.attributes(rec)
        if rec["split"] in be.LABELLED:
            st.caption(
                f"Outcome: {be.label_text(rec['is_fraud'], rec['split'])}. Known only after the fact; "
                "the model never sees it."
            )


def render() -> None:
    ctx = be.require()
    if ctx is None:
        return
    ui.restore(P)
    ui.page_header(
        "Transaction Explorer",
        "Find any scored transaction, then select it to see the model's estimate and why.",
        scope=True,
    )
    facets = be.scope_facets(ctx.scope, ctx.version)
    if not facets:
        ui.note("No scored transactions in this population.", "warn")
        return
    f = _filters(ctx, facets)
    if f is None:
        ui.remember(P)
        return

    ss = st.session_state
    sig = (f, ss.get(P + "sort"), ss.get(P + "desc"), ss.get(P + "size"))
    if ss.get("_ex_sig") != sig:
        ss[P + "page"] = 1
        ss["_ex_sig"] = sig
    ss.setdefault(P + "sort", "Risk score")
    ss.setdefault(P + "desc", True)
    ss.setdefault(P + "size", 25)
    ss.setdefault(P + "page", 1)

    s = st.columns([1, 1.6, 0.7, 2.2], vertical_alignment="bottom")
    s[0].selectbox("Sort by", list(be.SORTS), key=P + "sort")
    s[1].segmented_control(
        "Order", [True, False], key=P + "desc", format_func=lambda d: "High → low" if d else "Low → high"
    )
    s[2].selectbox("Rows", [25, 50, 100], key=P + "size")
    size = int(ss[P + "size"])
    df, total = be.query_transactions(
        f, ss[P + "sort"], bool(ss[P + "desc"] is not False), ss[P + "page"] - 1, size, ctx.version
    )
    pages = max(1, math.ceil(total / size))
    if ss[P + "page"] > pages:
        ss[P + "page"] = pages
    s[3].markdown(
        f"<div style='text-align:right;color:{ui.MUTED};padding-bottom:.55rem;font-size:14px'>"
        f"<b class='fl-mono' style='color:{ui.TEXT}'>{total:,}</b> transaction{'' if total == 1 else 's'}</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        if df.empty:
            ui.note(
                "No transactions match these filters."
                if f.transaction_id is None
                else f"No scored transaction with ID {f.transaction_id} under the current model.",
                "warn",
            )
        else:
            if f.transaction_id is not None and df["split"].iloc[0] != ctx.scope:
                ui.note(
                    f"Found in <b>{ui.esc(be.SCOPES.get(df['split'].iloc[0], ('another population',))[0])}</b>, "
                    "outside the current scope."
                )
            sel = _table(df)
            rows = sel.selection.rows if sel else []
            if rows:
                r = df.iloc[rows[0]]
                ui.select_transaction(r["transaction_id"], r["split"])
            elif f.transaction_id is not None:
                ui.select_transaction(df["transaction_id"].iloc[0], df["split"].iloc[0])

        def _move(step: int) -> None:
            ss[P + "page"] = min(pages, max(1, ss[P + "page"] + step))

        p = st.columns([0.6, 1.3, 0.6, 2.2], vertical_alignment="center")
        p[0].button(
            "‹",
            on_click=_move,
            args=(-1,),
            disabled=ss[P + "page"] <= 1,
            width="stretch",
            help="Previous page",
        )
        p[1].number_input("Page", 1, pages, key=P + "page", label_visibility="collapsed")
        p[2].button(
            "›",
            on_click=_move,
            args=(1,),
            disabled=ss[P + "page"] >= pages,
            width="stretch",
            help="Next page",
        )
        p[3].markdown(
            f"<div style='color:{ui.MUTED};font-size:14px'>Page {ss[P + 'page']} of {pages:,}</div>",
            unsafe_allow_html=True,
        )

    with right, st.container(border=True):
        _detail(ctx)
    ui.remember(P)
