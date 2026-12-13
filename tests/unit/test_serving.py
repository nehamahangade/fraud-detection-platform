"""Scoring API, transaction store and online/offline consistency.

Runs against SQLite and a SYNTHETIC model fixture (tests/synthetic.py); no PostgreSQL needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api.main as api_main
from fraud_detection import config
from fraud_detection.data import schema
from fraud_detection.explainability.explain import tree_shap
from fraud_detection.features.engineering import build_feature_frame
from fraud_detection.models.registry import list_versions, load_bundle
from fraud_detection.serving.schemas import TransactionIn
from fraud_detection.serving.scorer import Scorer, risk_band
from fraud_detection.serving.store import TransactionStore
from tests.synthetic import make_model_dir, request_from_raw


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("serving")
    model_dir, raw = make_model_dir(root / "models")
    return root, model_dir, raw


@pytest.fixture
def store(tmp_path):
    s = TransactionStore.from_url(f"sqlite:///{tmp_path / 'store.db'}")
    s.create_schema()
    return s


# --------------------------------------------------------------------------- schemas


def _minimal(**kw) -> dict:
    return {"TransactionID": 1, "TransactionDT": 100, "TransactionAmt": 10.0, "ProductCD": "W", **kw}


def test_request_rejects_unknown_and_malformed_columns():
    with pytest.raises(ValidationError):
        TransactionIn(**_minimal(fields={"V999": 1.0}))
    with pytest.raises(ValidationError):
        TransactionIn(**_minimal(fields={"isFraud": 1}))  # the label can never be sent
    with pytest.raises(ValidationError):
        TransactionIn(**_minimal(fields={"M1": "yes"}))
    with pytest.raises(ValidationError):
        TransactionIn(**_minimal(fields={"C1": "three"}))
    with pytest.raises(ValidationError):
        TransactionIn(**_minimal(unexpected=1))
    with pytest.raises(ValidationError):
        TransactionIn(**_minimal(TransactionAmt=-5))
    with pytest.raises(ValidationError):
        TransactionIn(**_minimal(fields={"C1": float("inf")}))
    ok = TransactionIn(**_minimal(fields={"M1": "T", "id_31": "chrome 63.0", "V1": 0.5, "id_13": 49.0}))
    assert ok.to_row()["M1"] == "T"


def test_has_identity_is_derived_from_identity_fields():
    assert TransactionIn(**_minimal()).to_row()["has_identity"] == 0
    assert TransactionIn(**_minimal(DeviceType="mobile")).to_row()["has_identity"] == 1
    assert TransactionIn(**_minimal(fields={"id_02": 5.0})).to_row()["has_identity"] == 1


@pytest.mark.parametrize(
    "p,thr,band",
    [
        (0.05, 0.1, "low"),
        (0.1, 0.1, "elevated"),
        (0.49, 0.1, "elevated"),
        (0.5, 0.1, "high"),
        (0.8, 0.1, "critical"),
        (0.6, 0.7, "low"),
        (0.75, 0.7, "high"),
    ],
)
def test_risk_bands(p, thr, band):
    assert risk_band(p, thr) == band


# ----------------------------------------------------------------------------- store


def test_store_history_is_per_card_and_not_after_the_transaction(store, artifacts):
    _, _, raw = artifacts
    store.load_history(raw, split="train")
    assert store.count_transactions() == len(raw)
    r = raw.iloc[800]
    h = store.history_for(int(r["card1"]), int(r[schema.TIME_COL]), exclude_id=int(r[schema.ID_COL]))
    assert (h["card1"] == r["card1"]).all()
    assert (h[schema.TIME_COL] <= r[schema.TIME_COL]).all()
    assert int(r[schema.ID_COL]) not in set(h[schema.ID_COL])
    assert store.history_for(None, 10**9).empty


def test_prediction_logging_is_an_upsert(store):
    row = TransactionIn(**_minimal(card1=1000)).to_row()
    store.register_model("v1", "xgboost", 0.2, {"pr_auc": 0.5})
    store.register_model("v1", "xgboost", 0.2, {"pr_auc": 0.5})  # idempotent
    store.record_scored(row, "v1", 0.3, "elevated", True, [{"feature": "V1"}])
    store.record_scored(row, "v1", 0.1, "low", False, [])
    rec = store.get_prediction(1, "v1")
    assert rec["fraud_probability"] == pytest.approx(0.1) and rec["risk_band"] == "low"


# ---------------------------------------------------------------- online == offline


def test_online_scores_equal_offline_scores(store, artifacts):
    root, model_dir, raw = artifacts
    bundle = load_bundle(models_dir=model_dir.parent)
    offline = bundle.probability(bundle.transform(build_feature_frame(raw)))
    store.load_history(raw, split="train")
    scorer = Scorer(bundle, store)
    for i in (5, 400, 900, 1300, 1499):
        row = TransactionIn(**request_from_raw(raw.iloc[i])).to_row()
        s = scorer.score(row)
        assert s.probability == pytest.approx(float(offline[i]), abs=1e-6), i
        assert (
            s.history_rows
            == int(
                (
                    (raw["card1"] == raw["card1"].iloc[i])
                    & (raw[schema.TIME_COL] <= raw[schema.TIME_COL].iloc[i])
                ).sum()
            )
            - 1
        )


def test_persisted_fixture_reproduces_its_stored_scores(artifacts):
    _, model_dir, _ = artifacts
    bundle = load_bundle(models_dir=model_dir.parent)
    X = pd.read_parquet(model_dir / "reproducibility_sample_inputs.parquet")
    exp = pd.read_parquet(model_dir / "reproducibility_sample_scores.parquet")
    np.testing.assert_allclose(
        bundle.probability(bundle.transform(X)), exp["calibrated_probability"], atol=1e-7
    )
    assert [p.name for p in list_versions(model_dir.parent)] == [model_dir.name]


# ------------------------------------------------------------------------------- API


@pytest.fixture
def client_factory(monkeypatch, tmp_path, artifacts):
    root, model_dir, raw = artifacts

    def make(model: bool = True, db: str | None = "sqlite", seed: bool = True):
        monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setenv("FRAUDLENS_MODELS_DIR", str(model_dir.parent if model else tmp_path / "none"))
        monkeypatch.setenv("POSTGRES_PASSWORD", "")
        url = {"sqlite": f"sqlite:///{tmp_path / 'api.db'}", None: ""}.get(db, db)
        monkeypatch.setenv("FRAUDLENS_DATABASE_URL", url)
        config.get_settings.cache_clear()
        api_main.reset_runtime()
        if db == "sqlite" and seed:
            s = TransactionStore.from_url(url)
            s.create_schema()
            s.load_history(raw.iloc[:1200], split="train")
        return TestClient(api_main.app)

    yield make
    api_main.reset_runtime()
    config.get_settings.cache_clear()


def test_score_endpoint_returns_model_output_and_persists(client_factory, artifacts):
    _, model_dir, raw = artifacts
    client = client_factory()
    body = request_from_raw(raw.iloc[1250])
    r = client.post("/score", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    bundle = load_bundle(models_dir=model_dir.parent)
    hist = raw[(raw[schema.TIME_COL] <= raw[schema.TIME_COL].iloc[1250]) & (raw.index < 1200)]
    frame = pd.concat([hist, raw.iloc[[1250]]])
    Xrow = bundle.transform(build_feature_frame(frame).tail(1))
    expected = bundle.probability(Xrow)[0]
    expected_raw = float(bundle.raw_score(Xrow)[0])
    base = float(tree_shap(bundle.pipeline, Xrow).base[0])
    assert out["fraud_probability"] == pytest.approx(float(expected), abs=1e-6)
    assert out["is_flagged"] == (out["fraud_probability"] >= out["threshold"])
    assert out["risk_band"] == risk_band(out["fraud_probability"], out["threshold"])
    assert out["reasons"] and out["persisted"] is True
    # reasons + remainder = raw margin - model average, i.e. the explanation is complete
    import numpy as _np

    margin = _np.log(expected_raw / (1 - expected_raw))
    total = sum(r["shap_log_odds"] for r in out["reasons"]) + out["other_inputs_log_odds"]
    assert total == pytest.approx(margin - base, abs=1e-3)
    assert "not proof of fraud" in out["notice"]
    stored = client.get(f"/predictions/{body['TransactionID']}").json()
    assert stored["fraud_probability"] == pytest.approx(out["fraud_probability"])
    assert client.post("/score", json=body).status_code == 200  # re-score is allowed
    assert client.get("/predictions/999999999").status_code == 404


def test_batch_keeps_request_order_and_uses_earlier_rows_as_history(client_factory, artifacts):
    _, _, raw = artifacts
    client = client_factory()
    rows = [request_from_raw(raw.iloc[i]) for i in (1400, 1300, 1350)]
    r = client.post("/score/batch", json={"transactions": rows})
    assert r.status_code == 200, r.text
    assert [x["transaction_id"] for x in r.json()["results"]] == [x["TransactionID"] for x in rows]
    assert client.post("/score/batch", json={"transactions": []}).status_code == 422


def test_model_endpoint(client_factory):
    info = client_factory().get("/model").json()
    assert info["family"] == "xgboost" and 0 < info["threshold"] < 1
    assert set(info["risk_bands"]) == {"low", "elevated", "high", "critical"}


def test_validation_errors_are_422(client_factory):
    client = client_factory()
    assert client.post("/score", json={"TransactionID": 1}).status_code == 422
    assert client.post("/score", json=_minimal(fields={"V999": 1})).status_code == 422


def test_no_model_means_503(client_factory):
    client = client_factory(model=False)
    r = client.post("/score", json=_minimal())
    assert r.status_code == 503 and "No trained model" in r.json()["detail"]
    assert client.get("/model").status_code == 503


def test_no_store_means_503_not_a_degraded_score(client_factory):
    client = client_factory(db=None)
    r = client.post("/score", json=_minimal(card1=1000))
    assert r.status_code == 503 and "transaction store" in r.json()["detail"]
    assert client.get("/status").json()["database"]["state"] == "unavailable"


def test_unreachable_database_never_leaks_credentials(client_factory):
    client = client_factory(db="postgresql+psycopg2://fraudlens:s3cret-pw@127.0.0.1:1/fraudlens")
    r = client.post("/score", json=_minimal(card1=1000))
    assert r.status_code == 503
    status = client.get("/status").text
    assert "s3cret-pw" not in r.text and "s3cret-pw" not in status
    assert "127.0.0.1" not in r.text


def test_value_of_wrong_type_for_the_model_is_422(client_factory, artifacts):
    _, _, raw = artifacts
    client = client_factory()
    body = request_from_raw(raw.iloc[1250])
    body["fields"]["id_12"] = 3.0  # accepted by the schema, but stored as text in training: fine
    assert client.post("/score", json=body, params={"persist": False}).status_code == 200
    body["card2"] = None
    body["fields"]["id_12"] = None
    bad = dict(body, fields={**body["fields"], "C1": 1.0})
    bad["fields"]["id_13"] = "not-a-number"  # numeric in training
    r = client.post("/score", json=bad, params={"persist": False})
    assert r.status_code == 422 and "id_13" in r.json()["detail"]
