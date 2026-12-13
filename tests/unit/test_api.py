import pytest
from fastapi.testclient import TestClient

from api.main import app
from fraud_detection import config


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FRAUDLENS_MODELS_DIR", str(tmp_path / "models"))
    config.get_settings.cache_clear()
    yield TestClient(app)
    config.get_settings.cache_clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_status_reports_setup_required_without_data_or_model(client):
    body = client.get("/status").json()
    assert body["data"]["state"] == "setup_required"
    assert "docs/dataset.md" in body["data"]["detail"]
    assert body["model"]["state"] == "not_trained"


def test_no_scoring_endpoint_exists_before_a_model_is_trained(client):
    assert client.post("/predict", json={}).status_code == 404
