"""FraudLens console design system: colours, type, CSS, Plotly template and HTML components.

One place for every visual decision, so the six views read as one product.

Identity: a forensic case-file look. Graphite surfaces and warm off-white text; serif headings;
monospaced figures, IDs and scores, set like evidence; sections divided by hairline rules
rather than boxed cards. Teal marks neutral analytical elements and the active state; amber
marks warnings; coral and brick red mark high and critical risk.

Colour rules:
- Chart series use the fixed categorical order teal, violet, ochre, rose (validated for
  colour-vision deficiency on the graphite surface; never cycled).
- Risk bands are an ordinal warm ramp (sand, coral, brick) after a neutral slate for low,
  always shown with the band name, never by colour alone.
- Status colours (ok / warning / critical) are reserved for system and monitoring states.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ------------------------------------------------------------------ palette
BG = "#131416"  # graphite
PANEL = "#1A1C1F"  # charcoal
PANEL_2 = "#202327"
BORDER = "#2E3136"
GRID = "#25282C"
TEXT = "#E6E2DA"  # warm off-white
STRONG = "#F4F1EA"
MUTED = "#A29E95"
FAINT = "#76726B"
ACCENT = "#2EA898"  # teal: analytical, active
ACCENT_SOFT = "#6CC4B7"
ACCENT_DIM = "#1F4A45"

OK = "#7BB38E"  # sage
WARN = "#E0B252"  # amber
CRIT = "#D65A4E"  # restrained red

SERIES = ["#2EA898", "#8F86E0", "#B79B2E", "#D9669B"]  # teal, violet, ochre, rose; fixed order
BAND_COLORS = {"low": "#7F918A", "elevated": "#EBCB7A", "high": "#E68A58", "critical": "#BF3A35"}
BAND_LABELS = {"low": "Low", "elevated": "Elevated", "high": "High", "critical": "Critical"}
BAND_ORDER = ["low", "elevated", "high", "critical"]
STATUS_COLORS = {
    "new": ACCENT_SOFT,
    "under_review": WARN,
    "escalated": BAND_COLORS["high"],
    "resolved": OK,
    "false_positive": MUTED,
}
LEVEL_COLORS = {"ok": OK, "warn": WARN, "crit": CRIT, "info": ACCENT_SOFT, "mute": MUTED}

SANS = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif'
SERIF = 'Charter, "Bitstream Charter", "Iowan Old Style", "Sitka Text", Cambria, Georgia, serif'
MONO = '"SF Mono", ui-monospace, Menlo, Consolas, "Liberation Mono", monospace'

#: Page order, shown as the index in the sidebar and in each page header.
PAGE_INDEX = {
    "Command Center": "01",
    "Transaction Explorer": "02",
    "Investigation Workbench": "03",
    "Fraud Intelligence": "04",
    "Model Lab": "05",
    "Model Operations": "06",
}

CSS = f"""
<style>
/* Type scale (base 15px): page title 30 serif, section 19, figures 28 mono, body 15, tables 14,
   labels 12.5. Corners are nearly square; sections are ruled, not boxed. */
.stApp {{ background: {BG}; }}
.block-container {{ padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1400px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
::selection {{ background: {ACCENT_DIM}; }}

/* ---------- sidebar: an index, not buttons ---------- */
section[data-testid="stSidebar"][data-collapsed="false"] {{ width: 276px !important; min-width: 276px !important; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
[data-testid="stSidebarContent"] {{ display: flex; flex-direction: column; }}
[data-testid="stSidebarUserContent"] {{ margin-top: auto; padding-bottom: 1.2rem; }}
[data-testid="stSidebarNavSeparator"] {{ display: none; }}
[data-testid="stSidebarHeader"] {{ padding: 1.6rem 1.25rem 1rem 1.25rem; }}
[data-testid="stSidebarHeader"] img, img[data-testid="stSidebarLogo"] {{ height: 2.6rem !important;
    width: auto !important; max-width: 200px !important; pointer-events: none; }}
/* The logo's image box is wider than its slot and Streamlit stacks it at z-index 999990, so it
   covered the native collapse button: clicks landed on the logo. Keep the button on top. */
[data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"] {{ position: relative;
    z-index: 999995; }}
[data-testid="stSidebarNav"] {{ padding: .4rem 0 0 0; }}
[data-testid="stSidebarNavItems"] {{ counter-reset: flnav; padding: 0 .8rem 0 .9rem; }}
[data-testid="stSidebarNavItems"] li {{ counter-increment: flnav; }}
[data-testid="stSidebarNav"] a {{ background: transparent !important; border-radius: 0; margin: 0;
    padding: .62rem .3rem .62rem .8rem; border-left: 2px solid transparent; gap: .75rem; }}
[data-testid="stSidebarNav"] a::before {{ content: counter(flnav, decimal-leading-zero); font-family: {MONO};
    font-size: 12px; color: {FAINT}; letter-spacing: .04em; }}
[data-testid="stSidebarNav"] a span {{ font-size: 14.5px; color: {MUTED}; font-weight: 450; }}
[data-testid="stSidebarNav"] a:hover span {{ color: {STRONG}; }}
[data-testid="stSidebarNav"] a:hover::before {{ color: {MUTED}; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ border-left-color: {ACCENT}; }}
[data-testid="stSidebarNav"] a[aria-current="page"]::before {{ color: {ACCENT_SOFT}; }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: {STRONG}; font-weight: 600; }}
.fl-sys {{ border-top: 1px solid {BORDER}; padding-top: 1rem; }}
.fl-sys .h {{ font-family: {MONO}; color: {FAINT}; font-size: 11.5px; letter-spacing: .12em;
    text-transform: uppercase; margin-bottom: .5rem; }}
.fl-sys .r {{ display: flex; align-items: center; gap: .6rem; font-size: 13.5px; color: {MUTED}; padding: .2rem 0; }}
.fl-sys .r b {{ margin-left: auto; font-family: {MONO}; font-weight: 500; font-size: 12px;
    letter-spacing: .04em; text-transform: uppercase; }}
.fl-dot {{ width: 7px; height: 7px; display: inline-block; flex: none; }}

/* ---------- headings ---------- */
.fl-head {{ margin-bottom: .4rem; }}
.fl-head .i {{ font-family: {MONO}; font-size: 12px; letter-spacing: .14em; color: {ACCENT_SOFT};
    text-transform: uppercase; }}
.fl-head .i span {{ color: {FAINT}; }}
.fl-head .i .fl-demo {{ margin-left: 1rem; padding: .12rem .5rem; border: 1px solid {WARN}; color: {WARN};
    font-weight: 500; font-size: 11px; letter-spacing: .1em; text-transform: uppercase; border-radius: 2px; }}
.fl-synthetic {{ margin: -.2rem 0 1rem; padding: .55rem .8rem; border: 1px solid {WARN}; border-left-width: 4px;
  color: {WARN}; font-size: .86rem; font-weight: 600; letter-spacing: .01em; }}
.fl-head .t {{ font-family: {SERIF}; font-size: 31px; font-weight: 600; color: {STRONG}; line-height: 1.15;
    margin-top: .35rem; letter-spacing: -.005em; }}
.fl-head .d {{ color: {MUTED}; font-size: 15px; margin-top: .45rem; max-width: 70ch; line-height: 1.55; }}
.fl-sec {{ margin: 0 0 .9rem 0; }}
.fl-sec .t {{ color: {STRONG}; font-weight: 600; font-size: 18.5px; line-height: 1.3; letter-spacing: .005em; }}
.fl-sec .n {{ color: {FAINT}; font-size: 13px; margin-top: .2rem; }}

/* ---------- ruled sections instead of cards ---------- */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {{ background: transparent !important;
    border: none !important; border-top: 1px solid {BORDER} !important; border-radius: 0 !important;
    padding: 1.2rem 0 .3rem 0 !important; }}
[data-testid="stExpander"] details {{ border: none; border-top: 1px solid {BORDER}; border-bottom: 1px solid {BORDER};
    border-radius: 0; background: transparent; }}
[data-testid="stExpander"] summary {{ padding-left: 0; }}
[data-testid="stExpander"] summary p {{ font-size: 15px; color: {TEXT}; }}
[data-testid="stExpander"] summary:hover p {{ color: {STRONG}; }}
[data-testid="stExpander"] summary svg {{ color: {ACCENT_SOFT}; }}

/* ---------- controls ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap: 2rem; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: .65rem 0; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 15px; color: {MUTED}; }}
.stTabs [aria-selected="true"] p {{ color: {STRONG}; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {ACCENT}; height: 2px; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.3rem; }}
[data-testid="stWidgetLabel"] p {{ font-size: 13px; color: {MUTED}; letter-spacing: .01em; }}
[data-testid="stCaptionContainer"] {{ font-size: 13px; color: {FAINT}; }}
button[kind="primary"], button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {{ background: {ACCENT}; border-color: {ACCENT}; color: #0E1312; }}
button[kind="primary"] p, button[data-testid="stBaseButton-primaryFormSubmit"] p {{ color: #0E1312; font-weight: 600; }}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
    background: {ACCENT_SOFT}; border-color: {ACCENT_SOFT}; }}
div[data-testid="stDataFrame"] {{ border-radius: 2px; }}

/* ---------- figures: a ledger strip ---------- */
.fl-metrics {{ display: grid; border-top: 1px solid {BORDER}; border-bottom: 1px solid {BORDER};
    margin: .2rem 0 1.2rem 0; overflow: hidden; }}
.fl-metric {{ padding: 1rem 1.3rem 1.05rem 1.3rem; border-left: 1px solid {BORDER}; border-top: 1px solid {BORDER};
    margin: -1px 0 0 -1px; min-width: 0; }}
.fl-metric.c0 {{ padding-left: 0; }}
@media (max-width: 1180px) {{
  .fl-metrics {{ grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)) !important; }}
  .fl-metric.c0 {{ padding-left: 1.3rem; }}
  .fl-metric .v {{ font-size: 24px; }}
}}
.fl-metric .k {{ font-family: {MONO}; color: {MUTED}; font-size: 12px; letter-spacing: .09em;
    text-transform: uppercase; }}
.fl-metric .v {{ font-family: {MONO}; color: {STRONG}; font-size: 28px; font-weight: 500; line-height: 1.15;
    margin-top: .5rem; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }}
.fl-metric .s {{ color: {FAINT}; font-size: 12.5px; margin-top: .4rem; line-height: 1.4; }}

/* ---------- marks: risk band, case status, chips ---------- */
.fl-band {{ font-family: {MONO}; font-size: 12px; font-weight: 600; letter-spacing: .08em;
    display: inline-flex; align-items: center; gap: .45rem; text-transform: uppercase; }}
.fl-band i {{ width: 9px; height: 9px; display: inline-block; }}
.fl-case {{ font-family: {MONO}; font-size: 11.5px; font-weight: 600; letter-spacing: .09em; text-transform: uppercase;
    border: 1px solid; padding: .16rem .5rem; border-radius: 2px; display: inline-block; }}
.fl-chip {{ font-family: {MONO}; font-size: 11.5px; letter-spacing: .06em; text-transform: uppercase;
    padding: .16rem .5rem; border: 1px solid; border-radius: 2px; white-space: nowrap; display: inline-block; }}
.fl-ok {{ color: {OK}; border-color: {OK}66; }}
.fl-warn {{ color: {WARN}; border-color: {WARN}66; }}
.fl-crit {{ color: {CRIT}; border-color: {CRIT}66; }}
.fl-info {{ color: {ACCENT_SOFT}; border-color: {ACCENT}66; }}
.fl-mute {{ color: {MUTED}; border-color: {BORDER}; }}

/* ---------- callouts ---------- */
.fl-note {{ border-left: 2px solid {ACCENT}; background: {PANEL}; padding: .8rem 1.05rem; color: {TEXT};
    font-size: 14.5px; line-height: 1.55; }}
.fl-note.warn {{ border-left-color: {WARN}; }}
.fl-note.crit {{ border-left-color: {CRIT}; }}
.fl-note.ok {{ border-left-color: {OK}; }}
.fl-note b {{ color: {STRONG}; }}

/* ---------- facts ---------- */
.fl-kv {{ display: grid; grid-template-columns: minmax(110px, 38%) 1fr; font-size: 15px; }}
.fl-kv .k, .fl-kv .v {{ padding: .45rem 0; border-bottom: 1px dotted {BORDER}; }}
.fl-kv .k {{ color: {MUTED}; }}
.fl-kv .v {{ color: {TEXT}; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }}

/* ---------- risk score with its scale ---------- */
.fl-score .l {{ font-family: {MONO}; color: {MUTED}; font-size: 12px; letter-spacing: .09em; text-transform: uppercase; }}
.fl-score .row {{ display: flex; align-items: baseline; gap: 1rem; margin-top: .35rem; }}
.fl-score .p {{ font-family: {MONO}; font-size: 40px; font-weight: 500; line-height: 1; letter-spacing: -.03em;
    font-variant-numeric: tabular-nums; }}
.fl-scale {{ position: relative; height: 6px; display: flex; gap: 2px; margin: .9rem 0 .35rem 0; max-width: 320px; }}
.fl-scale span {{ height: 100%; opacity: .55; }}
.fl-scale em {{ position: absolute; top: -5px; width: 2px; height: 16px; background: {STRONG}; }}
.fl-scale-x {{ display: flex; justify-content: space-between; max-width: 320px; font-family: {MONO};
    font-size: 11px; color: {FAINT}; }}
.fl-score .x {{ color: {FAINT}; font-size: 12.5px; margin-top: .5rem; }}

/* ---------- evidence: reasons ---------- */
.fl-reason {{ display: grid; grid-template-columns: 16px 1fr 76px; gap: .8rem; align-items: start;
    padding: .75rem 0; border-bottom: 1px dotted {BORDER}; font-size: 15px; line-height: 1.45; }}
.fl-reason:last-child {{ border-bottom: none; }}
.fl-reason .g {{ font-size: 11px; padding-top: .2rem; }}
.fl-reason .dot {{ width: 7px; height: 7px; margin-top: .5rem; }}
.fl-reason .sub {{ color: {MUTED}; font-size: 13px; }}
.fl-reason .w {{ font-family: {MONO}; font-size: 13px; color: {TEXT}; text-align: right; }}
.fl-reason .w .bar {{ height: 3px; margin: .45rem 0 0 auto; }}

/* ---------- case history ---------- */
.fl-timeline {{ border-left: 1px solid {BORDER}; margin-left: .25rem; padding-left: 1.1rem; }}
.fl-timeline .e {{ position: relative; padding: .3rem 0 1rem 0; font-size: 14.5px; line-height: 1.5; }}
.fl-timeline .e:before {{ content: ""; position: absolute; left: -1.45rem; top: .7rem; width: 7px; height: 7px;
    background: {ACCENT}; }}
.fl-timeline .m {{ font-family: {MONO}; color: {FAINT}; font-size: 12px; margin-top: .2rem; }}
.fl-mono {{ font-family: {MONO}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------- plotly
def _template() -> go.layout.Template:
    t = go.layout.Template()
    axis = dict(
        gridcolor=GRID,
        zeroline=False,
        showline=True,
        linecolor=BORDER,
        ticks="",
        tickfont=dict(color=MUTED, size=12, family=MONO),
        title=dict(font=dict(color=MUTED, size=13)),
    )
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, size=13, color=TEXT),
        colorway=SERIES,
        margin=dict(l=8, r=12, t=30, b=8),
        title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left", y=0.98),
        xaxis=axis | dict(showgrid=False),
        yaxis=axis | dict(showline=False),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=MUTED, size=13)
        ),
        hoverlabel=dict(bgcolor=PANEL_2, bordercolor=BORDER, font=dict(color=TEXT, size=13, family=SANS)),
        bargap=0.28,
    )
    return t


pio.templates["fraudlens"] = _template()
pio.templates.default = "fraudlens"


def style(fig: go.Figure, height: int = 300, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, template="fraudlens")
    if title is not None:
        fig.update_layout(title=title)
    return fig


# --------------------------------------------------------------- components
def esc(x) -> str:
    return html.escape(str(x))


def chip(text: str, level: str = "mute") -> str:
    return f'<span class="fl-chip fl-{level}">{esc(text)}</span>'


def band_badge(band: str) -> str:
    """A risk band: square swatch + name, always written out."""
    c = BAND_COLORS.get(band, MUTED)
    return f'<span class="fl-band" style="color:{c}"><i style="background:{c}"></i>{esc(BAND_LABELS.get(band, band))}</span>'


def status_badge(status: str, label: str) -> str:
    """An investigation case status: outlined tag."""
    c = STATUS_COLORS.get(status, MUTED)
    return f'<span class="fl-case" style="color:{c};border-color:{c}88">{esc(label)}</span>'


def risk_scale(p: float, threshold: float) -> str:
    """The four bands drawn to scale (0–1) with a marker at the estimate."""
    edges = [0.0, threshold, 0.5, 0.8, 1.0]
    segs = "".join(
        f'<span style="flex:{edges[i + 1] - edges[i]:.4f};background:{BAND_COLORS[b]}"></span>'
        for i, b in enumerate(BAND_ORDER)
    )
    pos = min(max(float(p), 0.0), 1.0) * 100
    return (
        f'<div class="fl-scale">{segs}<em style="left:calc({pos:.2f}% - 1px)"></em></div>'
        f'<div class="fl-scale-x"><span>0</span><span>{threshold:.3f}</span><span>0.5</span>'
        f"<span>0.8</span><span>1</span></div>"
    )


def page_header(title: str, description: str, scope: bool = False) -> None:
    """Page index, serif title and one-line purpose; ``scope`` adds the population selector."""
    import backend as be  # lazy: backend imports this module

    idx = PAGE_INDEX.get(title, "")
    demo = '<b class="fl-demo">Demo — Read Only</b>' if be.read_only() else ""
    head = (
        f'<div class="fl-head"><div class="i">{esc(idx)} <span>/ 06</span>{demo}</div>'
        f'<div class="t">{esc(title)}</div><div class="d">{esc(description)}</div></div>'
    )
    st.markdown(head, unsafe_allow_html=True)
    if be.synthetic_demo():
        st.markdown(f'<div class="fl-synthetic">{esc(be.SYNTHETIC_NOTICE)}</div>', unsafe_allow_html=True)
    if scope:
        scope_control()


def _sync_scope() -> None:
    v = st.session_state.get("scope_pick")
    if v:
        st.session_state["scope"] = v


def scope_control() -> None:
    """Which scored population the Command Center, Explorer and Workbench show (kept in ``scope``)."""
    import backend as be  # lazy: backend imports this module

    b, _ = be.bundle()
    e, _ = be.engine()
    counts = be.scope_counts(b.version) if (b is not None and e is not None) else {}
    options = [s for s in be.SCOPES if counts.get(s)]
    if not options:
        return
    ss = st.session_state
    if ss.get("scope") not in options:
        ss["scope"] = options[0]
    ss["scope_pick"] = ss["scope"]
    short = {"holdout": "Holdout", "test": be.term("Kaggle test"), "live": "API intake"}
    st.segmented_control(
        "Population",
        options,
        key="scope_pick",
        on_change=_sync_scope,
        format_func=lambda s: f"{short.get(s, s)} · {counts.get(s, 0):,}",
        help="; ".join(f"{be.SCOPES[s][0]}: {be.SCOPES[s][1]}" for s in options) + ".",
    )


def section(title: str, note: str = "") -> None:
    sub = f'<div class="n">{esc(note)}</div>' if note else ""
    st.markdown(f'<div class="fl-sec"><div class="t">{esc(title)}</div>{sub}</div>', unsafe_allow_html=True)


def metrics(items: list[tuple[str, str, str]], cols: int | None = None) -> None:
    """A ledger strip of figures: (label, value, sub-label), ``cols`` per row (default: all)."""
    n = cols or len(items)
    cells = "".join(
        f'<div class="fl-metric{" c0" if i % n == 0 else ""}"><div class="k">{esc(k)}</div>'
        f'<div class="v">{esc(v)}</div><div class="s">{esc(s)}</div></div>'
        for i, (k, v, s) in enumerate(items)
    )
    st.markdown(
        f'<div class="fl-metrics" style="grid-template-columns:repeat({n},minmax(0,1fr))">{cells}</div>',
        unsafe_allow_html=True,
    )


strip = metrics  # older name


def note(text: str, kind: str = "") -> None:
    """A callout. ``text`` may contain <b> only; everything else is escaped by the caller."""
    st.markdown(f'<div class="fl-note {kind}">{text}</div>', unsafe_allow_html=True)


def kv(rows: list[tuple[str, str]]) -> None:
    body = "".join(f'<div class="k">{esc(k)}</div><div class="v">{v}</div>' for k, v in rows)
    st.markdown(f'<div class="fl-kv">{body}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ format
def pct(x: float, digits: int = 1) -> str:
    if x is None or x != x:
        return "—"
    return f"{x:.{digits}%}"


def prob(p: float) -> str:
    """Never print 100.0% or 0.0% for a model estimate."""
    if p is None or p != p:
        return "—"
    if p > 0.999:
        return ">99.9%"
    if p < 0.001:
        return "<0.1%"
    return f"{p:.1%}"


def narrative_md(text: str) -> str:
    """Markdown for an explain_text narrative: headings as paragraphs, '  - x' lines as bullets."""
    out: list[str] = []
    for line in text.splitlines():
        if line.startswith("  -"):
            out.append(f"- {esc(line.strip(' -'))}")
        else:
            out += ["", esc(line), ""]
    return "\n".join(out)


def risk_column(label: str = "Risk"):
    """Column config for a probability column already formatted with :func:`prob`."""
    return st.column_config.TextColumn(label, help="Calibrated fraud probability from the persisted model.")


def num(x: float, digits: int = 0) -> str:
    if x is None or x != x:
        return "—"
    return f"{x:,.{digits}f}"


def money(x: float) -> str:
    return "—" if x is None or x != x else f"${x:,.2f}"


def rel_time(dt: int) -> str:
    """Dataset time is seconds from an undisclosed reference point: shown as day + clock."""
    d, rem = divmod(int(dt), 86_400)
    h, rem = divmod(rem, 3600)
    return f"Day {d} · {h:02d}:{rem // 60:02d}"


# ------------------------------------------------------------ page state
#: st.Page objects by name, set by app.py, so views can link to each other.
PAGES: dict = {}
_KEEP = "_keep_"


def restore(prefix: str) -> None:
    """Bring back a page's widget values after the user visited another page.

    Streamlit drops widget state when a widget is not drawn in a run, so every page copies its
    values (keys starting with ``prefix``) aside with :func:`remember` and restores them here.
    """
    for k in [k for k in st.session_state if k.startswith(_KEEP + prefix)]:
        wk = k[len(_KEEP) :]
        if wk not in st.session_state:
            st.session_state[wk] = st.session_state[k]


def remember(prefix: str) -> None:
    for k in [k for k in st.session_state if k.startswith(prefix)]:
        st.session_state[_KEEP + k] = st.session_state[k]


def preset(key: str, value) -> None:
    """Set a widget value from another page (e.g. a chart drill-down) before it is drawn."""
    st.session_state[_KEEP + key] = value
    st.session_state.pop(key, None)


def goto(page: str) -> None:
    if page in PAGES:
        st.switch_page(PAGES[page])


def select_transaction(tid: int, split: str) -> None:
    st.session_state["tid"] = int(tid)
    st.session_state["tid_split"] = split
