"""Column contract for the IEEE-CIS Fraud Detection dataset (Vesta / Kaggle, 2019).

The column families below follow the competition's published data description. Many
features are deliberately masked by the data provider; their meaning is documented in
docs/data_dictionary.md only as far as the provider disclosed it.
"""

from __future__ import annotations

import re

ID_COL = "TransactionID"
TARGET_COL = "isFraud"
TIME_COL = "TransactionDT"
AMOUNT_COL = "TransactionAmt"


def _range(prefix: str, n: int, sep: str = "") -> list[str]:
    return [f"{prefix}{sep}{i}" for i in range(1, n + 1)]


CARD_COLS = _range("card", 6)
ADDR_COLS = ["addr1", "addr2"]
DIST_COLS = ["dist1", "dist2"]
EMAIL_COLS = ["P_emaildomain", "R_emaildomain"]
C_COLS = _range("C", 14)
D_COLS = _range("D", 15)
M_COLS = _range("M", 9)
V_COLS = _range("V", 339)

TRANSACTION_FEATURE_COLS = (
    [TIME_COL, AMOUNT_COL, "ProductCD"]
    + CARD_COLS
    + ADDR_COLS
    + DIST_COLS
    + EMAIL_COLS
    + C_COLS
    + D_COLS
    + M_COLS
    + V_COLS
)
TRAIN_TRANSACTION_COLS = [ID_COL, TARGET_COL] + TRANSACTION_FEATURE_COLS
TEST_TRANSACTION_COLS = [ID_COL] + TRANSACTION_FEATURE_COLS

IDENTITY_ID_COLS = [f"id_{i:02d}" for i in range(1, 39)]
IDENTITY_COLS = [ID_COL] + IDENTITY_ID_COLS + ["DeviceType", "DeviceInfo"]

# Provider-declared categorical features (the rest are numeric).
CATEGORICAL_COLS = (
    ["ProductCD"]
    + CARD_COLS
    + ADDR_COLS
    + EMAIL_COLS
    + M_COLS
    + ["DeviceType", "DeviceInfo"]
    + [f"id_{i}" for i in range(12, 39)]
)

DEVICE_FAMILY = frozenset({"DeviceType", "DeviceInfo"})

# Columns that must never be model inputs.
NON_FEATURE_COLS = frozenset({ID_COL, TARGET_COL})

# test_identity.csv ships with "id-01" style headers; train uses "id_01".
_ID_HYPHEN = re.compile(r"^id-(\d{2})$")


def normalize_identity_columns(columns: list[str]) -> list[str]:
    """Map test-file 'id-01' headers to the train-file 'id_01' convention."""
    return [_ID_HYPHEN.sub(r"id_\1", c) for c in columns]


def feature_group(column: str) -> str:
    """Assign a column to its documented feature family (used for missingness and EDA)."""
    if column in (ID_COL, TARGET_COL):
        return "key"
    if column in (TIME_COL, AMOUNT_COL, "ProductCD"):
        return "transaction"
    if column in DEVICE_FAMILY:
        return "device"
    for prefix, group in (
        ("card", "card"),
        ("addr", "address"),
        ("dist", "distance"),
        ("id_", "identity"),
    ):
        if column.startswith(prefix):
            return group
    if column in EMAIL_COLS:
        return "email"
    m = re.fullmatch(r"([CDMV])\d+", column)
    if m:
        return {"C": "counting", "D": "timedelta", "M": "match", "V": "vesta"}[m.group(1)]
    return "engineered"
