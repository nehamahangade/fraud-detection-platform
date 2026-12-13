"""FraudLens hosted demo: the analyst console on SYNTHETIC data (Streamlit Community Cloud entry point).

The hosted app has no access to the IEEE-CIS competition data or the project's trained model,
neither of which may be redistributed. On first start this entry point builds a synthetic
dataset, a demo model trained only on it, a read-only transaction store and the saved reports
(``fraud_detection.demo.build``), then runs the unchanged console on top of them in read-only
demo mode. Every page states that its contents are synthetic.

Run locally:
    streamlit run dashboard/demo_app.py
"""

from __future__ import annotations

import os
import runpy
import sys
import threading
import time
from pathlib import Path

import streamlit as st

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))  # the package is not pip-installed on the hosting service

from fraud_detection.demo import build as demo  # noqa: E402 - imports nothing that reads the config

st.set_page_config(
    page_title="FraudLens · Synthetic Demo",
    page_icon=str(Path(__file__).parent / "assets" / "icon.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _build_in_background(root: str) -> dict:
    """Start the one-off build in a thread that outlives any visitor's session; returns its progress."""
    state = {"label": "Starting", "step": 0, "total": len(demo.STEPS) + 1, "failed": False}

    def run() -> None:
        try:
            demo.build(Path(root), lambda label, i, n: state.update(label=label, step=i, total=n))
        except Exception:  # noqa: BLE001 - visitors get a plain message; details stay in the build logs
            state["failed"] = True

    threading.Thread(target=run, name="fraudlens-demo-build", daemon=True).start()
    return state


root = demo.default_root()
if not demo.is_built(root):
    state = _build_in_background(str(root))
    if state["failed"]:
        _build_in_background.clear()  # the next visit starts a fresh attempt
        st.error("The synthetic demo could not be prepared on this server. Please try again later.")
        st.stop()
    with st.status("Preparing the synthetic demo (first start only, a few minutes)…", expanded=True):
        st.write(
            "FraudLens is generating artificial transactions and running its own pipeline on them: "
            "profiling, model training, explanations, scoring and monitoring. No competition data is used."
        )
        st.progress(
            state["step"] / state["total"], text=f"{state['step']}/{state['total']} · {state['label']}"
        )
    time.sleep(3)
    st.rerun()

os.environ.update(
    FRAUDLENS_ROOT=str(root),
    FRAUDLENS_DATABASE_URL=demo.DB_URL,
    FRAUDLENS_MODE="demo",  # read-only: the store is opened read-only and write commands are refused
    FRAUDLENS_DEMO_DATA="synthetic",
)
runpy.run_path(str(Path(__file__).parent / "app.py"), run_name="__main__")
