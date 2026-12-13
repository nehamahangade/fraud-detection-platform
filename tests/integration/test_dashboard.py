"""Real data: every console view renders, and analyst interactions reach the store.

Runs the views with Streamlit's AppTest against a COPY of the local SQLite store
(data/processed/fraudlens.db), so recording a case action never touches the real store.
The scoring API is pointed at a closed port: views must fall back and say so.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.models.registry import list_versions

DB = PROJECT_ROOT / "data" / "processed" / "fraudlens.db"
DASH = PROJECT_ROOT / "dashboard"
VIEWS = ["command_center", "explorer", "workbench", "intelligence", "model_lab", "operations"]

pytestmark = [
    pytest.mark.requires_data,
    pytest.mark.skipif(
        not list_versions() or not DB.is_file(),
        reason="needs a trained model and the scored store data/processed/fraudlens.db",
    ),
]


@pytest.fixture(scope="module")
def db_copy(tmp_path_factory) -> Path:
    dest = tmp_path_factory.mktemp("dash") / "fraudlens.db"
    src, dst = sqlite3.connect(f"file:{DB}?mode=ro", uri=True), sqlite3.connect(dest)
    with dst:
        src.backup(dst)  # consistent copy even if the console is reading the original
    src.close()
    dst.close()
    return dest


def _flagged_without_case(db: Path, split: str) -> int:
    with sqlite3.connect(db) as c:
        (tid,) = c.execute(
            """SELECT p.transaction_id FROM predictions p JOIN transactions t USING (transaction_id)
               WHERE t.split = ? AND p.is_flagged = 1 AND p.source = 'batch'
                 AND p.transaction_id NOT IN (SELECT transaction_id FROM investigation_cases)
               ORDER BY p.fraud_probability DESC LIMIT 1""",
            (split,),
        ).fetchone()
    return int(tid)


def _app(view: str, db: Path, scope: str, tid: int | None = None):
    from streamlit.testing.v1 import AppTest

    code = f"""
import os, sys
os.environ["FRAUDLENS_DATABASE_URL"] = "sqlite:///{db}"
os.environ["FRAUDLENS_API_URL"] = "http://127.0.0.1:9"
sys.path.insert(0, {str(DASH)!r})
from fraud_detection.config import get_settings
get_settings.cache_clear()
import streamlit as st, ui
ui.inject_css()
ss = st.session_state
ss.setdefault("scope", {scope!r})
ss.setdefault("analyst", "integration-test")
tid = {tid!r}
if tid is not None:
    ss.setdefault("tid", tid)
    ss.setdefault("tid_split", {scope!r})
from views import {view}
{view}.render()
"""
    return AppTest.from_string(code, default_timeout=240)


@pytest.fixture(autouse=True)
def _restore_settings():
    from fraud_detection.config import get_settings

    yield
    get_settings.cache_clear()  # the app script changed the environment for this process


@pytest.mark.parametrize("scope", ["holdout", "test"])
@pytest.mark.parametrize("view", VIEWS)
def test_every_view_renders_without_errors(view, scope, db_copy, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_DATABASE_URL", f"sqlite:///{db_copy}")
    at = _app(view, db_copy, scope).run()
    assert not at.exception, [e.value for e in at.exception]
    missing = ("No model available", "store unavailable", "No database")
    broken = [
        m.value for m in at.markdown if "fl-note crit" in m.value and any(w in m.value for w in missing)
    ]
    assert not broken, broken  # store or model unavailable (drift findings are expected critical notes)
    assert any("fl-head" in m.value for m in at.markdown), "page header not rendered"


def test_workbench_action_is_persisted_with_an_audit_event(db_copy, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_DATABASE_URL", f"sqlite:///{db_copy}")
    tid = _flagged_without_case(db_copy, "holdout")
    at = _app("workbench", db_copy, "holdout", tid).run()
    assert not at.exception

    # an inconsistent action is refused and nothing is written
    status = next(s for s in at.selectbox if s.label == "Case status")
    status.set_value("resolved")
    next(b for b in at.button if b.label == "Save action").click()
    at.run()
    assert any("Not saved" in m.value for m in at.markdown)
    with sqlite3.connect(db_copy) as c:
        assert c.execute("SELECT COUNT(*) FROM case_events WHERE transaction_id=?", (tid,)).fetchone()[0] == 0

    # a valid action is saved with the analyst and note
    status = next(s for s in at.selectbox if s.label == "Case status")
    status.set_value("escalated")
    at.text_area[0].input("Card used on three devices in an hour")
    next(b for b in at.button if b.label == "Save action").click()
    at.run()
    assert not at.exception
    with sqlite3.connect(db_copy) as c:
        case = c.execute(
            "SELECT status, analyst_decision, assignee FROM investigation_cases WHERE transaction_id=?",
            (tid,),
        ).fetchone()
        events = c.execute(
            "SELECT analyst, action, from_status, to_status, note FROM case_events WHERE transaction_id=?",
            (tid,),
        ).fetchall()
    assert case == ("escalated", None, "integration-test")
    assert events == [
        ("integration-test", "status_change", "new", "escalated", "Card used on three devices in an hour")
    ]


def test_explorer_search_selects_the_transaction_across_scopes(db_copy, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_DATABASE_URL", f"sqlite:///{db_copy}")
    tid = _flagged_without_case(db_copy, "test")
    at = _app("explorer", db_copy, "holdout").run()
    at.text_input(key="ex_search").input(str(tid)).run()
    assert not at.exception
    assert at.session_state["tid"] == tid and at.session_state["tid_split"] == "test"
    assert any("outside the current scope" in m.value for m in at.markdown)
    at.text_input(key="ex_search").input("abc").run()
    assert any("whole numbers" in m.value for m in at.markdown)


def test_demo_mode_workbench_is_read_only_but_shows_the_case(db_copy, monkeypatch):
    """FRAUDLENS_MODE=demo: no decision form, a clear notice, history still shown, store unchanged."""
    monkeypatch.setenv("FRAUDLENS_DATABASE_URL", f"sqlite:///{db_copy}")
    monkeypatch.setenv("FRAUDLENS_MODE", "demo")
    tid = _flagged_without_case(db_copy, "holdout")
    with sqlite3.connect(db_copy) as c:
        before = c.execute("SELECT COUNT(*) FROM case_events").fetchone()[0]
    at = _app("workbench", db_copy, "holdout", tid).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not [b for b in at.button if b.label == "Save action"]
    assert not at.text_area  # no note field
    text = " ".join(m.value for m in at.markdown)
    assert "Read-only: decisions, notes and status changes cannot be recorded here." in text
    assert "Case history" in text
    with sqlite3.connect(db_copy) as c:
        assert c.execute("SELECT COUNT(*) FROM case_events").fetchone()[0] == before


@pytest.mark.parametrize("view", VIEWS)
def test_demo_mode_every_view_renders_read_only(view, db_copy, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_DATABASE_URL", f"sqlite:///{db_copy}")
    monkeypatch.setenv("FRAUDLENS_MODE", "demo")
    at = _app(view, db_copy, "holdout").run()
    assert not at.exception, [e.value for e in at.exception]
    assert not [
        b for b in at.button if b.label in ("Save action", "Re-run monitoring", "Re-run monitoring report")
    ]
    assert not at.text_area  # no note fields anywhere


def test_event_processing_speaks_plainly(db_copy, monkeypatch):
    """Rejected events show plain reasons; raw validator messages stay in Technical details."""
    monkeypatch.setenv("FRAUDLENS_DATABASE_URL", f"sqlite:///{db_copy}")
    with sqlite3.connect(db_copy) as c:
        run = c.execute(
            "SELECT run_id FROM event_log WHERE status = 'rejected' ORDER BY received_at DESC LIMIT 1"
        ).fetchone()
    if run is None:
        pytest.skip("no rejected events in the local store")
    at = _app("operations", db_copy, "holdout")
    at.session_state["op_run"] = run[0]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    raw = ("JSONDecodeError", "transaction.", "Input should", "Value error")
    tech = next(e for e in at.expander if e.label == "Technical details")
    tech_ids = {id(d) for d in tech.dataframe}
    main = [d.value.to_string() for d in at.dataframe if id(d) not in tech_ids]
    assert any("Rejected (not scored)" in t for t in main)
    assert not [t for t in main if any(r in t for r in raw)]
    assert any(any(r in d.value.to_string() for r in raw) for d in tech.dataframe)
    words = " ".join(m.value for m in at.markdown)
    assert "Events received" in words and "Batch consistency" in words
