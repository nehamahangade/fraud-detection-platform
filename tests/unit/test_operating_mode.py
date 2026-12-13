"""Operating modes: local development writes; the public demo (FRAUDLENS_MODE=demo) never does.

Runs against temporary SQLite files and a SYNTHETIC model fixture (tests/synthetic.py). The last
test opens the real local store read-only, when it exists, and checks it is left byte-for-byte
unchanged.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import api.main as api_main
from fraud_detection import config
from fraud_detection.config import PROJECT_ROOT, ReadOnlyModeError, get_settings
from fraud_detection.serving.cases import CaseStore
from fraud_detection.serving.schemas import TransactionIn
from fraud_detection.serving.store import TransactionStore, make_engine
from tests.synthetic import make_model_dir, request_from_raw

REAL_DB = PROJECT_ROOT / "data" / "processed" / "fraudlens.db"


@pytest.fixture
def mode(monkeypatch):
    """Switch the process between modes; settings are re-read on every switch."""

    def set_mode(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv("FRAUDLENS_MODE", raising=False)
        else:
            monkeypatch.setenv("FRAUDLENS_MODE", value)
        config.get_settings.cache_clear()

    yield set_mode
    config.get_settings.cache_clear()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _counts(url: str) -> dict[str, int]:
    eng = make_engine(url, read_only=True)
    with eng.connect() as c:
        out = {
            t: int(c.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one())
            for t in ("transactions", "predictions", "investigation_cases", "case_events", "model_versions")
        }
    eng.dispose()
    return out


@pytest.fixture
def seeded(tmp_path, mode):
    """A store with one resolved case and its history, written in local mode."""
    mode(None)
    url = f"sqlite:///{tmp_path / 'store.db'}"
    store = TransactionStore.from_url(url)
    store.create_schema()
    cases = CaseStore(store.engine)
    cases.update(7, analyst="ann", status="under_review", note="first look")
    cases.update(7, analyst="ann", status="resolved", decision="confirmed_fraud", note="confirmed")
    store.engine.dispose()
    return url, tmp_path / "store.db"


# ------------------------------------------------------------------- configuration


def test_default_mode_is_local_and_writable(mode):
    mode(None)
    assert get_settings().fraudlens_mode == "local" and not get_settings().read_only
    config.require_writable("anything")  # no error


def test_demo_mode_must_be_set_explicitly_and_typos_are_rejected(mode):
    mode("demo")
    assert get_settings().read_only
    with pytest.raises(ReadOnlyModeError):
        config.require_writable("Saving")
    mode("public")  # not a mode: refused rather than silently writable
    with pytest.raises(ValidationError):
        get_settings()


# ------------------------------------------------------------------- local mode


def test_local_mode_saves_decisions_notes_and_history(seeded):
    url, _ = seeded
    cases = CaseStore(TransactionStore.from_url(url).engine)
    assert cases.get(7)["status"] == "resolved"
    assert cases.get(7)["analyst_decision"] == "confirmed_fraud"
    cases.update(7, analyst="ben", note="added context")
    hist = cases.history(7)
    assert list(hist["action"]) == ["status_change", "status_change", "note"]
    assert list(hist["note"]) == ["first look", "confirmed", "added context"]


# -------------------------------------------------------------------- demo mode


def test_demo_mode_rejects_every_case_modification(seeded, mode):
    url, path = seeded
    before = _sha(path)
    mode("demo")
    cases = CaseStore(TransactionStore.from_url(url).engine)
    attempts = [
        dict(transaction_id=7, analyst="x", note="a note"),  # note on an existing case
        dict(transaction_id=7, analyst="x", status="under_review"),  # reopening
        dict(transaction_id=7, analyst="x", status="false_positive"),  # changing the outcome
        dict(transaction_id=8, analyst="x", status="escalated"),  # creating a case
    ]
    for kw in attempts:
        with pytest.raises(ReadOnlyModeError):
            cases.update(**kw)
    # existing cases and their history stay readable
    assert cases.get(7)["status"] == "resolved"
    assert len(cases.history(7)) == 2
    assert cases.get(8) is None
    assert _sha(path) == before


def test_demo_engine_is_read_only_in_the_database_itself(seeded, mode):
    """Even SQL that skips every application check cannot change the store."""
    url, path = seeded
    before = _sha(path)
    mode("demo")
    eng = TransactionStore.from_url(url).engine
    for sql in (
        "INSERT INTO case_events (transaction_id, at, analyst, action) VALUES (7, '2026-01-01', 'x', 'note')",
        "UPDATE investigation_cases SET status = 'new'",
        "DELETE FROM case_events",
    ):
        with pytest.raises(OperationalError, match="readonly"), eng.begin() as c:
            c.execute(text(sql))
    eng.dispose()
    assert _sha(path) == before


def test_demo_mode_blocks_store_writes_and_write_commands(seeded, mode):
    url, path = seeded
    before = _sha(path)
    mode("demo")
    store = TransactionStore.from_url(url)
    row = TransactionIn(TransactionID=1, TransactionDT=100, TransactionAmt=10.0, ProductCD="W").to_row()
    import pandas as pd

    from fraud_detection.monitoring import run_monitoring
    from fraud_detection.serving import batch, events, load_history

    writes = [
        lambda: store.create_schema(),
        lambda: store.record_scored(row, "v1", 0.5, "high", True, []),
        lambda: store.register_model("v1", "xgboost", 0.1, {}),
        lambda: store.record_scoring_run(window="holdout"),
        lambda: store.save_batch_predictions(pd.DataFrame(), "v1"),
        lambda: store.load_history(pd.DataFrame(), split="train"),
        lambda: batch.main(["holdout"]),
        lambda: load_history.main(),
        lambda: run_monitoring.main(),
        lambda: events.EventProcessor(None, store),
    ]
    for w in writes:
        with pytest.raises(ReadOnlyModeError):
            w()
    assert _sha(path) == before


# --------------------------------------------------------------------------- API


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    model_dir, raw = make_model_dir(tmp_path_factory.mktemp("mode") / "models")
    return model_dir, raw


@pytest.fixture
def api_store(tmp_path, monkeypatch, mode, artifacts):
    """Seed a store in local mode (history + one stored prediction), then return a client factory."""
    model_dir, raw = artifacts
    url = f"sqlite:///{tmp_path / 'api.db'}"
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FRAUDLENS_MODELS_DIR", str(model_dir.parent))
    monkeypatch.setenv("POSTGRES_PASSWORD", "")
    monkeypatch.setenv("FRAUDLENS_DATABASE_URL", url)
    mode(None)
    s = TransactionStore.from_url(url)
    s.create_schema()
    s.load_history(raw.iloc[:1200], split="train")
    stored = request_from_raw(raw.iloc[1210])
    s.record_scored(TransactionIn(**stored).to_row(), "v-seed", 0.42, "high", True, [])
    s.engine.dispose()

    def client(m: str | None) -> TestClient:
        mode(m)
        api_main.reset_runtime()
        return TestClient(api_main.app)

    yield client, url, tmp_path / "api.db", raw, stored
    api_main.reset_runtime()


def test_demo_api_never_persists_even_when_asked(api_store):
    client_for, url, path, raw, _ = api_store
    before_counts, before_sha = _counts(url), _sha(path)
    client = client_for("demo")
    assert client.get("/status").json()["mode"] == "demo"
    body = request_from_raw(raw.iloc[1250])
    for params in ({}, {"persist": "true"}, {"persist": True}):
        r = client.post("/score", json=body, params=params)
        assert r.status_code == 200, r.text
        assert r.json()["persisted"] is False
    rows = [request_from_raw(raw.iloc[i]) for i in (1300, 1350)]
    r = client.post("/score/batch", json={"transactions": rows}, params={"persist": "true"})
    assert r.status_code == 200, r.text
    assert all(x["persisted"] is False for x in r.json()["results"])
    assert client.get(f"/predictions/{body['TransactionID']}").status_code == 404  # nothing stored
    assert _counts(url) == before_counts
    assert _sha(path) == before_sha


def test_demo_api_keeps_read_only_features(api_store):
    client_for, _, _, raw, stored = api_store
    client = client_for("demo")
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model").status_code == 200
    r = client.post("/score", json=request_from_raw(raw.iloc[1250]), params={"persist": False})
    assert r.status_code == 200 and r.json()["reasons"]  # scoring and explanations still work


def test_local_api_still_persists(api_store):
    client_for, url, _, raw, _ = api_store
    client = client_for(None)
    assert client.get("/status").json()["mode"] == "local"
    before = _counts(url)["predictions"]
    r = client.post("/score", json=request_from_raw(raw.iloc[1250]))
    assert r.status_code == 200 and r.json()["persisted"] is True
    assert _counts(url)["predictions"] == before + 1


# ------------------------------------------------------------- the real local store


@pytest.mark.skipif(not REAL_DB.is_file(), reason="no local store at data/processed/fraudlens.db")
def test_demo_mode_leaves_the_real_store_byte_for_byte_unchanged(mode):
    before = _sha(REAL_DB)
    mode("demo")
    url = f"sqlite:///{REAL_DB}"
    eng = TransactionStore.from_url(url).engine
    with pytest.raises(ReadOnlyModeError):
        CaseStore(eng).update(1, analyst="x", status="escalated")
    with pytest.raises(OperationalError, match="readonly"), eng.begin() as c:
        c.execute(text("DELETE FROM case_events"))
    with eng.connect() as c:
        assert c.execute(text("SELECT COUNT(*) FROM predictions")).scalar_one() > 0  # reads work
    eng.dispose()
    assert _sha(REAL_DB) == before
