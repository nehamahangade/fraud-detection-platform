import pytest
from pydantic import ValidationError

from fraud_detection.config import (
    PROJECT_ROOT,
    Settings,
    ValidationConfig,
    get_config,
)
from fraud_detection.data import schema


def test_column_families_match_published_layout():
    # train_transaction.csv has 394 columns, identity files 41 (competition data description)
    assert len(schema.TRAIN_TRANSACTION_COLS) == 394
    assert len(schema.TEST_TRANSACTION_COLS) == 393
    assert len(schema.IDENTITY_COLS) == 41
    assert len(set(schema.TRAIN_TRANSACTION_COLS)) == 394


def test_identity_hyphen_headers_are_normalized():
    assert schema.normalize_identity_columns(["TransactionID", "id-01", "id-38", "DeviceType"]) == [
        "TransactionID",
        "id_01",
        "id_38",
        "DeviceType",
    ]


@pytest.mark.parametrize(
    "col,group",
    [
        ("isFraud", "key"),
        ("TransactionAmt", "transaction"),
        ("card4", "card"),
        ("addr1", "address"),
        ("dist2", "distance"),
        ("P_emaildomain", "email"),
        ("C13", "counting"),
        ("D15", "timedelta"),
        ("M4", "match"),
        ("V258", "vesta"),
        ("id_31", "identity"),
        ("DeviceInfo", "device"),
        ("amt_log", "engineered"),
    ],
)
def test_feature_group(col, group):
    assert schema.feature_group(col) == group


def test_project_config_loads_and_is_temporal():
    cfg = get_config()
    assert cfg.validation.strategy == "temporal"
    assert cfg.data.target_column == schema.TARGET_COL
    assert cfg.random_seed == 42


def test_split_fractions_must_sum_to_one():
    with pytest.raises(ValidationError, match="sum to 1.0"):
        ValidationConfig(
            strategy="temporal", train_fraction=0.7, validation_fraction=0.2, holdout_fraction=0.2, gap_days=0
        )


def test_random_split_strategy_is_rejected():
    with pytest.raises(ValidationError, match="temporal"):
        ValidationConfig(
            strategy="random", train_fraction=0.7, validation_fraction=0.15, holdout_fraction=0.15, gap_days=0
        )


def test_settings_resolve_relative_paths_against_project_root(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", "somewhere/data")
    s = Settings(_env_file=None)
    assert s.raw_dir == PROJECT_ROOT / "somewhere" / "data" / "raw"
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(tmp_path))
    assert Settings(_env_file=None).raw_dir == tmp_path / "raw"
