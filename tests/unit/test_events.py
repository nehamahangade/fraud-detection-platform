"""Event workflow (validate -> score -> log) and the shared batch feature path.

SQLite store and the SYNTHETIC model fixture (tests/synthetic.py); no real data needed.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from fraud_detection.data import schema
from fraud_detection.features.engineering import build_feature_frame
from fraud_detection.models.registry import load_bundle
from fraud_detection.serving.events import EventProcessor, RunStats, read_jsonl
from fraud_detection.serving.scorer import (
    HISTORY_INPUTS,
    Scorer,
    conform,
    feature_rows,
    history_rows,
    training_dtypes,
)
from fraud_detection.serving.store import TransactionStore, event_log
from tests.synthetic import make_model_dir, request_from_raw


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    model_dir, raw = make_model_dir(tmp_path_factory.mktemp("events") / "models")
    return load_bundle(models_dir=model_dir.parent), raw


@pytest.fixture
def setup(tmp_path, artifacts):
    bundle, raw = artifacts
    store = TransactionStore.from_url(f"sqlite:///{tmp_path / 'events.db'}")
    store.create_schema()
    store.load_history(raw, split="train")  # all earlier rows, as in production
    proc = EventProcessor(Scorer(bundle, store), store, run_id="test-run")
    return proc, store, bundle, raw


def _event(raw, i, **kw):
    return {"event_id": f"e{i}", "transaction": request_from_raw(raw.iloc[i]), **kw}


def _log(store):
    with store.engine.connect() as c:
        rows = c.execute(select(event_log).order_by(event_log.c.seq)).fetchall()
    return pd.DataFrame(rows, columns=[col.name for col in event_log.columns])


def test_valid_event_is_scored_logged_and_equals_offline(setup):
    proc, store, bundle, raw = setup
    offline = bundle.probability(bundle.transform(build_feature_frame(raw)))
    assert proc.handle(json.dumps(_event(raw, 1300))) == "scored"
    lg = _log(store)
    assert list(lg["status"]) == ["scored"] and lg.loc[0, "run_id"] == "test-run"
    assert lg.loc[0, "fraud_probability"] == pytest.approx(float(offline[1300]), abs=1e-6)
    assert lg.loc[0, "latency_ms"] > 0 and pd.isna(lg.loc[0, "batch_probability"])
    pred = store.get_prediction(int(raw.iloc[1300][schema.ID_COL]), bundle.version)
    assert pred["source"] == "stream"


def test_invalid_events_are_rejected_without_echoing_values(setup):
    proc, store, _, raw = setup
    bad_type = _event(raw, 1301)
    bad_type["transaction"]["fields"] = {"C1": "SECRET-VALUE"}
    unknown = _event(raw, 1302)
    unknown["transaction"]["fields"] = {"isFraud": 1}
    extra = _event(raw, 1303, routing="x")
    outcomes = [
        proc.handle(json.dumps(bad_type)),
        proc.handle(unknown),
        proc.handle(extra),
        proc.handle("{not json"),
        proc.handle("[1, 2]"),
        proc.handle({"transaction": request_from_raw(raw.iloc[1304])}),  # no event_id
        proc.handle("x" * 200_001),
    ]
    assert outcomes == ["rejected"] * 7
    lg = _log(store)
    assert (lg["status"] == "rejected").all() and lg["error"].notna().all()
    assert not lg["error"].str.contains("SECRET-VALUE").any()
    assert lg.loc[0, "event_id"] == "e1301" and "C1" in lg.loc[0, "error"]
    assert lg.loc[3, "error"].startswith("malformed event")
    assert proc.stats.rejected == 7 and proc.stats.scored == 0
    assert store.get_prediction(int(raw.iloc[1301][schema.ID_COL]), proc.version) is None


def test_store_failure_is_recorded_and_processing_continues(setup, monkeypatch):
    proc, store, _, raw = setup

    def broken(*a, **k):
        raise OperationalError("insert", {}, Exception("database is locked"))

    monkeypatch.setattr(store, "record_scored", broken)
    assert proc.handle(_event(raw, 1305)) == "failed"
    monkeypatch.undo()
    assert proc.handle(_event(raw, 1306)) == "scored"
    lg = _log(store)
    assert list(lg["status"]) == ["failed", "scored"]
    assert lg.loc[0, "error"] == "store error (OperationalError)"


def test_event_score_is_compared_with_an_existing_batch_score(setup):
    proc, store, bundle, raw = setup
    tid = int(raw.iloc[1310][schema.ID_COL])
    offline = bundle.probability(bundle.transform(build_feature_frame(raw)))
    batch = pd.DataFrame(
        {schema.ID_COL: [tid], "probability": [float(offline[1310])], "band": ["low"], "flagged": [False]}
    )
    store.save_batch_predictions(batch, bundle.version)
    summary = proc.run([_event(raw, 1310)])
    assert summary["compared_with_batch"] == 1
    assert summary["max_abs_diff_vs_batch"] < 1e-6
    assert _log(store).loc[0, "batch_probability"] == pytest.approx(float(offline[1310]))


def test_run_summary_has_no_latency_when_nothing_was_scored():
    s = RunStats("r", rejected=2).summary()
    assert s["processed"] == 2 and s["latency_p50_ms"] is None and s["max_abs_diff_vs_batch"] is None


def test_read_jsonl_skips_blank_lines(tmp_path):
    p = tmp_path / "ev.jsonl"
    p.write_text('{"a": 1}\n\n{"b": 2}\n')
    assert [json.loads(x) for x in read_jsonl(p)] == [{"a": 1}, {"b": 2}]


# ------------------------------------------------- batch path == build_feature_frame
def test_chunked_batch_features_equal_offline_features(artifacts):
    """The batch scorer's history_rows/feature_rows path gives the evaluated model inputs."""
    bundle, raw = artifacts
    dtypes = training_dtypes(bundle)
    feats = build_feature_frame(raw)
    offline = bundle.transform(feats).set_axis(feats[schema.ID_COL].to_numpy())
    order = [schema.TIME_COL, schema.ID_COL]
    raw = raw.sort_values(order, kind="mergesort").reset_index(drop=True)
    past, target = raw.iloc[:900], raw.iloc[900:].reset_index(drop=True)
    hist = history_rows(
        conform(target[HISTORY_INPUTS], dtypes, columns=HISTORY_INPUTS),
        conform(past[HISTORY_INPUTS], dtypes, columns=HISTORY_INPUTS),
    )
    parts = []
    for start in range(0, len(target), 250):  # chunks, as in serving.batch
        part = conform(target.iloc[start : start + 250], dtypes)
        parts.append(bundle.transform(feature_rows(part, hist.iloc[start : start + 250])))
    got = pd.concat(parts, ignore_index=True)
    want = offline.loc[target[schema.ID_COL].to_numpy()].reset_index(drop=True)
    np.testing.assert_allclose(bundle.probability(got), bundle.probability(want), rtol=0, atol=1e-9)
    pd.testing.assert_frame_equal(got, want, check_dtype=False)
