"""Real data: the API's scoring path reproduces the offline scores of the persisted model.

For holdout transactions saved with the model (reproducibility sample), the transaction store
is seeded with every labelled row of the same cards, then each transaction is sent through
request validation -> history lookup -> features -> model -> calibration. The result must equal
the probability stored at training time.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fraud_detection.config import get_settings
from fraud_detection.data import schema
from fraud_detection.models.registry import list_versions, load_bundle
from fraud_detection.serving.schemas import TransactionIn
from fraud_detection.serving.scorer import Scorer
from fraud_detection.serving.store import TransactionStore
from tests.synthetic import request_from_raw

S = get_settings()
CACHE = S.interim_dir / "train_merged.parquet"
pytestmark = [
    pytest.mark.requires_data,
    pytest.mark.skipif(
        not list_versions() or not CACHE.is_file(),
        reason="needs a trained model and data/interim/train_merged.parquet",
    ),
]

HISTORY_COLS = [
    schema.ID_COL,
    schema.TIME_COL,
    schema.AMOUNT_COL,
    schema.TARGET_COL,
    "ProductCD",
    "card1",
    "card4",
    "card6",
    "addr1",
    "D1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "has_identity",
]


def test_api_scoring_path_matches_offline_scores(tmp_path):
    bundle = load_bundle()
    expected = pd.read_parquet(bundle.path / "reproducibility_sample_scores.parquet")
    pick = expected.iloc[:: max(1, len(expected) // 40)].head(40)
    ids = pick[schema.ID_COL].astype(int).tolist()
    rows = pd.read_parquet(CACHE, filters=[(schema.ID_COL, "in", ids)])
    cards = sorted(int(c) for c in rows["card1"].dropna().unique())
    hist = pd.read_parquet(CACHE, columns=HISTORY_COLS, filters=[("card1", "in", cards)])
    store = TransactionStore.from_url(f"sqlite:///{tmp_path / 'store.db'}")
    store.create_schema()
    store.load_history(hist, split="train")
    scorer = Scorer(bundle, store)
    rows = rows.set_index(schema.ID_COL, drop=False)
    for tid, p in zip(pick[schema.ID_COL], pick["calibrated_probability"], strict=True):
        row = TransactionIn(**request_from_raw(rows.loc[int(tid)])).to_row()
        got = scorer.score(row)
        assert got.probability == pytest.approx(float(p), abs=1e-6), int(tid)
