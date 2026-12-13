"""FraudLens | Fraud Investigation & Risk Intelligence — analyst console.

Six views over the real IEEE-CIS data, the persisted model, its saved evaluation and
explanation outputs, the transaction store and the monitoring reports. The sidebar holds only
the brand and the six destinations; service health is shown in Model Operations. The
scored-population selector sits in the header of the pages it affects, and the analyst name is
entered with each case action.

Run (local SQLite store; see docs/dashboard.md):
    export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db
    streamlit run dashboard/app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="FraudLens · Fraud Investigation & Risk Intelligence",
    page_icon=str(Path(__file__).parent / "assets" / "icon.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
)

import backend as be  # noqa: E402 - after set_page_config
import ui  # noqa: E402
from views import (  # noqa: E402
    command_center,
    explorer,
    intelligence,
    model_lab,
    operations,
    workbench,
)

from fraud_detection import __version__  # noqa: E402

ui.inject_css()
_ASSETS = Path(__file__).parent / "assets"
st.logo(str(_ASSETS / "logo.svg"), size="large", icon_image=str(_ASSETS / "icon.svg"))

PAGES = {
    "command": st.Page(
        command_center.render,
        title="Command Center",
        default=True,
    ),
    "explorer": st.Page(explorer.render, title="Transaction Explorer", url_path="explorer"),
    "workbench": st.Page(workbench.render, title="Investigation Workbench", url_path="workbench"),
    "intelligence": st.Page(intelligence.render, title="Fraud Intelligence", url_path="intelligence"),
    "lab": st.Page(model_lab.render, title="Model Lab", url_path="model-lab"),
    "ops": st.Page(operations.render, title="Model Operations", url_path="operations"),
}
ui.PAGES = PAGES  # lets views link to each other with st.switch_page

nav = st.navigation(list(PAGES.values()))

# ----------------------------------------------------------- shared state
eng, _ = be.engine()
bundle, _ = be.bundle()
counts = be.scope_counts(bundle.version) if (eng is not None and bundle is not None) else {}
scopes = [s for s in be.SCOPES if counts.get(s)]
if scopes and st.session_state.get("scope") not in scopes:
    st.session_state["scope"] = scopes[0]
st.session_state.setdefault("analyst", "analyst")

with st.sidebar:
    st.caption(f"v{__version__}")  # the sidebar otherwise holds only the brand and the pages

nav.run()
