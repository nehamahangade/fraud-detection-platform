"""Investigation Workbench: the alert queue, one case file, and the analyst's actions on it."""

from __future__ import annotations

import math

import backend as be
import pandas as pd
import streamlit as st
import ui
from views import components as cp

from fraud_detection.serving.cases import OPEN_STATUSES, CaseError
from fraud_detection.serving.store import CASE_DECISIONS, CASE_STATUSES

P = "wb_"
QUEUE_SORTS = {
    "Highest risk": ("Risk score", True),
    "Newest": ("Time", True),
    "Largest amount": ("Amount", True),
}


def _invalidate() -> None:
    for fn in (be.case_queue_counts, be.transaction_record, be.query_transactions, be.all_case_counts):
        fn.clear()


def _queue(ctx) -> None:
    ss = st.session_state
    counts = be.case_queue_counts(ctx.scope, ctx.version)
    ss.setdefault(P + "status", ["new", "under_review", "escalated"])
    ss.setdefault(P + "sort", "Highest risk")
    ss.setdefault(P + "page", 1)
    st.pills(
        "Case status",
        list(CASE_STATUSES),
        key=P + "status",
        selection_mode="multi",
        format_func=lambda s: f"{be.CASE_LABEL[s]} · {counts.get(s, 0):,}",
        label_visibility="collapsed",
    )
    c = st.columns([1.3, 1], vertical_alignment="bottom")
    c[0].selectbox("Order by", list(QUEUE_SORTS), key=P + "sort")
    statuses = tuple(ss[P + "status"]) or tuple(CASE_STATUSES)
    sort, desc = QUEUE_SORTS[ss[P + "sort"]]
    size = 10
    f = be.Filters(scope=ctx.scope, flagged_only=True, case_status=statuses)
    sig = (f, sort)
    if ss.get("_wb_sig") != sig:
        ss[P + "page"] = 1
        ss["_wb_sig"] = sig
    df, total = be.query_transactions(f, sort, desc, ss[P + "page"] - 1, size, ctx.version)
    pages = max(1, math.ceil(total / size))
    c[1].markdown(
        f"<div style='text-align:right;color:{ui.MUTED};padding-bottom:.55rem;font-size:14px'>"
        f"<b style='color:{ui.TEXT}'>{total:,}</b> alerts</div>",
        unsafe_allow_html=True,
    )
    if df.empty:
        st.caption("No alerts with these statuses.")
        return
    view = pd.DataFrame(
        {
            "Transaction": df["transaction_id"],
            "When": [ui.rel_time(x) for x in df["transaction_dt"]],
            "Amount": df["amount"],
            "Risk": [ui.prob(x) for x in df["fraud_probability"]],
            "Band": [ui.BAND_LABELS[b] for b in df["risk_band"]],
            "Status": [be.CASE_LABEL.get(s or "new") for s in df["case_status"]],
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
        key="tbl_queue",
        column_config={
            "Transaction": st.column_config.NumberColumn(format="%d"),
            "Risk": ui.risk_column(),
            "Amount": st.column_config.NumberColumn(format="$%.2f"),
        },
    )
    if sel and sel.selection.rows:
        r = df.iloc[sel.selection.rows[0]]
        ui.select_transaction(r["transaction_id"], r["split"])

    def _move(step: int) -> None:
        ss[P + "page"] = min(pages, max(1, ss[P + "page"] + step))

    p = st.columns([1, 1, 1, 3], vertical_alignment="center")
    p[0].button(
        "‹", on_click=_move, args=(-1,), disabled=ss[P + "page"] <= 1, width="stretch", key="btn_wb_prev"
    )
    p[1].markdown(
        f"<div style='text-align:center;color:{ui.MUTED}'>{ss[P + 'page']} / {pages:,}</div>",
        unsafe_allow_html=True,
    )
    p[2].button(
        "›", on_click=_move, args=(1,), disabled=ss[P + "page"] >= pages, width="stretch", key="btn_wb_next"
    )


def _timeline(tid: int) -> None:
    store = be.cases()
    hist = store.history(tid) if store else pd.DataFrame()
    if hist.empty:
        st.caption("No analyst action yet. The alert is New until someone records a step.")
        return
    items = []
    for _, e in hist.iloc[::-1].iterrows():
        if e["action"] == "note":
            what = "added a note"
        elif e["from_status"] != e["to_status"]:
            what = f"{be.CASE_LABEL.get(e['from_status'], e['from_status'])} → <b>{be.CASE_LABEL.get(e['to_status'])}</b>"
        else:
            what = "updated the decision"
        dec = f" · decision: {be.DECISION_LABEL[e['decision']]}" if e["decision"] else ""
        note = f"<br>“{ui.esc(e['note'])}”" if e["note"] else ""
        items.append(
            f'<div class="e"><b>{ui.esc(e["analyst"])}</b> {what}{dec}{note}'
            f'<div class="m">{pd.Timestamp(e["at"]).strftime("%Y-%m-%d %H:%M:%S")} UTC</div></div>'
        )
    st.markdown(f'<div class="fl-timeline">{"".join(items)}</div>', unsafe_allow_html=True)


def _actions(rec: dict, ctx) -> None:
    tid = int(rec["transaction_id"])
    current = rec.get("case_status") or "new"
    if be.read_only():
        ui.section("Decision", "Read-only demonstration.")
        ui.note(
            "Recording decisions, notes and status changes is disabled in this public demo. The case "
            "status, decision and history are shown as recorded. Run FraudLens locally to use the full "
            "investigation workflow."
        )
        return
    ui.section("Decision", "Every change is written to the case's audit trail.")
    with st.form(f"frm_case_{tid}", clear_on_submit=True, border=False):
        c = st.columns(2, gap="medium")
        status = c[0].selectbox(
            "Case status", CASE_STATUSES, index=CASE_STATUSES.index(current), format_func=be.CASE_LABEL.get
        )
        decisions = [None, *CASE_DECISIONS]
        dec_now = rec.get("analyst_decision")
        decision = c[1].selectbox(
            "Analyst decision",
            decisions,
            index=decisions.index(dec_now) if dec_now in decisions else 0,
            format_func=lambda d: "— none —" if d is None else be.DECISION_LABEL[d],
            help="Recorded only when the case is Resolved (confirmed fraud or inconclusive) or marked False "
            "Positive (legitimate). Open cases carry no decision.",
        )
        note = st.text_area(
            "Analyst note", max_chars=2000, placeholder="What you checked and what you found…", height=110
        )
        a = st.columns([1.3, 1], gap="medium", vertical_alignment="bottom")
        analyst = a[0].text_input(
            "Analyst", value=st.session_state.get("analyst", ""), max_chars=60, help="Recorded on the action."
        )
        submitted = a[1].form_submit_button(
            "Save action", type="primary", icon=":material/save:", width="stretch"
        )
    if submitted:
        st.session_state["analyst"] = analyst.strip() or st.session_state.get("analyst", "")
        store = be.cases()
        if store is None:
            ui.note("The store is unavailable; nothing was saved.", "crit")
            return
        try:
            dec = decision if status not in OPEN_STATUSES else None
            if status == "false_positive":
                dec = "legitimate"
            store.update(
                tid,
                analyst=analyst,
                status=status,
                decision=dec,
                note=note,
                model_version=ctx.version,
            )
        except CaseError as e:
            msg = str(e)
            ui.note(f"<b>Not saved.</b> {ui.esc(msg[:1].upper() + msg[1:])}", "warn")
            return
        _invalidate()
        st.toast(f"Case {tid} saved: {be.CASE_LABEL[status]}.", icon=":material/check_circle:")
        st.rerun()


def render() -> None:
    ctx = be.require()
    if ctx is None:
        return
    ui.restore(P)
    ui.page_header(
        "Investigation Workbench",
        "One case at a time: read the model's reasons, check the transaction, record your decision. "
        "A risk estimate is a reason to look, not proof of fraud.",
        scope=True,
    )
    tid = st.session_state.get("tid")
    rec = be.transaction_record(tid, ctx.version) if tid else None
    with st.expander("Alert queue" + ("" if rec is None else " · choose another case"), expanded=rec is None):
        _queue(ctx)
    if rec is None:
        ui.note("Select an alert from the queue above, or open one from the Command Center or Explorer.")
        ui.remember(P)
        return

    status = rec.get("case_status") or "new"
    decision = (
        f"Decision: {be.DECISION_LABEL[rec['analyst_decision']]}"
        if rec.get("analyst_decision")
        else "No analyst decision yet"
    )
    with st.container(border=True):
        h = st.columns([1.1, 1.2, 1.1], gap="large", vertical_alignment="center")
        with h[0]:
            st.markdown(
                f"<div class='fl-score'><div class='l'>Case file</div></div>"
                f"<div style='font-size:23px;font-weight:650;white-space:nowrap;color:{ui.STRONG};font-family:{ui.SERIF};margin:.15rem 0 .5rem'>"
                f"Transaction {int(rec['transaction_id'])}</div>"
                + ui.status_badge(status, be.CASE_LABEL[status])
                + f"<div style='color:{ui.FAINT};font-size:13px;margin-top:.45rem'>{ui.esc(decision)}</div>",
                unsafe_allow_html=True,
            )
        with h[1]:
            cp.score_block(
                rec["fraud_probability"],
                rec["risk_band"],
                rec["is_flagged"],
                ctx.threshold,
                "Model estimate",
            )
        with h[2]:
            ui.kv(
                [
                    ("Amount", ui.esc(ui.money(float(rec["amount"])))),
                    ("When", ui.esc(ui.rel_time(rec["transaction_dt"]))),
                    ("Product", ui.esc(rec.get("product_cd") or "—")),
                ]
            )

    resp, source = cp.explain(rec)
    if resp is not None:
        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1, st.container(border=True):
            ui.section("Main contributing factors", "Inputs that moved this estimate most.")
            cp.reasons(resp, limit=5)
            cp.consistency_line(resp, rec, source)
        with c2, st.container(border=True):
            ui.section(
                "How the estimate was built",
                "Each input's contribution (SHAP), from the average transaction to this one.",
            )
            st.plotly_chart(cp.waterfall(resp, 380), width="stretch", config={"displayModeBar": False})

    c3, c4 = st.columns([1.2, 1], gap="large")
    with c3, st.container(border=True):
        _actions(rec, ctx)
    with c4, st.container(border=True):
        ui.section("Case history")
        _timeline(int(rec["transaction_id"]))

    if resp is not None:
        with st.expander("Plain-language summary and every listed reason"):
            cp.reasons(resp)
            st.markdown(ui.narrative_md(be.narrative(resp)))
    with st.expander("All transaction fields"):
        cp.attributes(rec)
        st.write("")
        cp.raw_fields(rec)
    if rec["split"] in be.LABELLED:
        with st.expander("Ground truth (evaluation only)"):
            st.caption(
                f"{be.label_text(rec['is_fraud'], rec['split'])}. This historical window has known outcomes, "
                "used to evaluate the model. A live queue would not have them when the analyst decides."
            )
    ui.remember(P)
