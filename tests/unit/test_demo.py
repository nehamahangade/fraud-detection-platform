"""The hosted SYNTHETIC demo: deterministic generator, valid file layout, demo wording.

The full build (fraud_detection.demo.build) runs the whole pipeline and takes about a minute;
it is exercised by starting dashboard/demo_app.py, not here.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.data import schema
from fraud_detection.data.acquisition import check_raw_data
from fraud_detection.data.loading import load_split
from fraud_detection.data.validation import validate_transactions
from fraud_detection.demo import build as demo_build
from fraud_detection.demo.synthetic import write_raw_files

ROOT = Path(__file__).resolve().parents[2]


def _digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.iterdir()):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("demo") / "raw"
    write_raw_files(d, n_train=3_000, n_test=800)
    return d


def test_generator_is_deterministic(raw_dir, tmp_path):
    write_raw_files(tmp_path / "again", n_train=3_000, n_test=800)
    assert _digest(raw_dir) == _digest(tmp_path / "again")


def test_files_follow_the_expected_layout(raw_dir):
    status = check_raw_data(raw_dir)
    assert status.ready_for_training
    header = pd.read_csv(raw_dir / "train_transaction.csv", nrows=0).columns.tolist()
    assert header == schema.TRAIN_TRANSACTION_COLS
    test_ident = pd.read_csv(raw_dir / "test_identity.csv", nrows=0).columns.tolist()
    assert "id-01" in test_ident  # the test identity file uses hyphenated headers, as the loader expects


def test_merged_training_frame_validates_and_has_a_plausible_fraud_rate(raw_dir):
    train = load_split(raw_dir, "train")
    validate_transactions(train, "train", labelled=True).raise_for_errors()
    rate = train[schema.TARGET_COL].mean()
    assert 0.01 < rate < 0.10
    assert train[schema.TIME_COL].is_monotonic_increasing


def test_ids_do_not_overlap_between_train_and_test(raw_dir):
    tr = pd.read_csv(raw_dir / "train_transaction.csv", usecols=[schema.ID_COL])[schema.ID_COL]
    te = pd.read_csv(raw_dir / "test_transaction.csv", usecols=[schema.ID_COL])[schema.ID_COL]
    assert not set(tr) & set(te)
    assert te.min() > tr.max()


def test_build_runs_in_its_own_root_with_a_relative_store():
    env = demo_build._env(Path("/tmp/fraudlens-demo-test"))
    assert env["FRAUDLENS_ROOT"] == "/tmp/fraudlens-demo-test"
    assert env["FRAUDLENS_DATABASE_URL"] == "sqlite:///data/processed/fraudlens.db"
    assert str(ROOT / "src") in env["PYTHONPATH"]
    assert demo_build.default_root().name == demo_build.BUILD_ID


def _backend(monkeypatch, synthetic: bool):
    pytest.importorskip("streamlit")
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    if synthetic:
        monkeypatch.setenv("FRAUDLENS_DEMO_DATA", "synthetic")
    else:
        monkeypatch.delenv("FRAUDLENS_DEMO_DATA", raising=False)
    sys.modules.pop("backend", None)
    import backend

    return backend


def test_demo_wording_never_names_the_real_data(monkeypatch):
    be = _backend(monkeypatch, synthetic=True)
    assert be.synthetic_demo()
    assert be.term("Where fraud concentrates in the labelled IEEE-CIS data.") == (
        "Where fraud concentrates in the labelled synthetic demo data."
    )
    assert be.term("the Kaggle test period has no labels") == "the unlabelled test period has no labels"
    assert "Kaggle" not in be.term("Replays feed real Kaggle-test transactions in time order")
    assert be.SCOPES["test"][0] == "Unlabelled test period"
    assert be.SYNTHETIC_NOTICE.startswith(
        "SYNTHETIC DEMO — All transactions, predictions, metrics and charts"
    )
    sys.modules.pop("backend", None)


def test_wording_is_unchanged_outside_the_demo(monkeypatch):
    be = _backend(monkeypatch, synthetic=False)
    assert not be.synthetic_demo()
    assert be.term("the Kaggle test period") == "the Kaggle test period"
    assert be.SCOPES["test"][0] == "Kaggle test period"
    sys.modules.pop("backend", None)
