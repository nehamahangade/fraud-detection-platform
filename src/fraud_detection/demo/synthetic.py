"""Deterministic SYNTHETIC transactions in the IEEE-CIS file layout, for the hosted demo.

Every value here is generated from a fixed random seed. Nothing is read from, sampled from or
fitted to the competition data. The files only share its column names, so the project's own
pipeline (loading, features, models, scoring, explanations, monitoring) can run unchanged.

The fraud label follows simple, documented rules (product, amount, e-mail domain, device,
time of day, account age and a few compromised cards with bursts of fraud), plus noise. Any
pattern the demo shows is a consequence of these rules, not a finding about real fraud.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.data import schema

SEED = 20240101
DAY = 86_400
TRAIN_DAYS = 120
TEST_DAYS = 30

PRODUCTS = np.array(["W", "C", "H", "R", "S"])
PRODUCT_P = np.array([0.62, 0.14, 0.09, 0.09, 0.06])
PRODUCT_RISK = {"W": 0.0, "C": 1.9, "H": 0.6, "R": 0.3, "S": 1.0}
EMAILS = np.array(
    [
        "gmail.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com",
        "icloud.com",
        "aol.com",
        "anonymous.com",
        "mail.com",
    ]
)
EMAIL_P = np.array([0.42, 0.16, 0.12, 0.08, 0.07, 0.05, 0.07, 0.03])
EMAIL_RISK = {"anonymous.com": 1.4, "mail.com": 1.8, "outlook.com": 0.5}
NETWORKS = np.array(["visa", "mastercard", "american express", "discover"])
NETWORK_P = np.array([0.64, 0.30, 0.04, 0.02])
DEVICES = np.array(["Windows", "iOS Device", "MacOS", "SM-G960U", "Moto G (5)", "Trident/7.0"])


def _transactions(n: int, start_day: int, days: int, first_id: int, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame(np.nan, index=range(n), columns=schema.TRAIN_TRANSACTION_COLS)
    df[schema.ID_COL] = np.arange(first_id, first_id + n)
    # daily volume with a weekly rhythm; time of day peaks in the evening
    day = np.sort(rng.integers(start_day, start_day + days, n))
    weekday_boost = np.where(day % 7 >= 5, 1.0, 0.0)
    hour = np.clip(rng.normal(15 + 2 * weekday_boost, 5, n), 0, 23.99)
    df[schema.TIME_COL] = (day * DAY + hour * 3600).astype(int)
    df = df.sort_values(schema.TIME_COL, kind="stable").reset_index(drop=True)
    df[schema.ID_COL] = np.arange(first_id, first_id + n)

    product = rng.choice(PRODUCTS, n, p=PRODUCT_P)
    df["ProductCD"] = product
    amount = np.round(np.exp(rng.normal(4.0, 0.9, n)), 2)
    amount = np.where(product == "C", np.round(amount * 0.4, 2), amount)
    df[schema.AMOUNT_COL] = np.clip(amount, 0.5, 5_000)

    n_cards = max(n // 6, 50)
    card = rng.integers(1000, 1000 + n_cards, n)
    df["card1"] = card
    df["card2"] = (card * 7) % 500 + 100
    df["card3"] = 150.0
    network_of_card = rng.choice(NETWORKS, n_cards, p=NETWORK_P)
    type_of_card = np.where(rng.random(n_cards) < 0.25, "credit", "debit")
    df["card4"] = network_of_card[card - 1000]
    df["card5"] = (card * 3) % 100 + 120
    df["card6"] = type_of_card[card - 1000]
    df["addr1"] = np.where(rng.random(n) < 0.88, (card * 11) % 300 + 100, np.nan)
    df["addr2"] = np.where(df["addr1"].notna(), 87.0, np.nan)
    df["dist1"] = np.where(rng.random(n) < 0.4, np.round(rng.exponential(30, n)), np.nan)
    df["P_emaildomain"] = rng.choice(EMAILS, n, p=EMAIL_P)
    df["R_emaildomain"] = np.where(rng.random(n) < 0.25, rng.choice(EMAILS, n, p=EMAIL_P), None)

    # counting features: activity on the card / address
    for i in range(1, 15):
        df[f"C{i}"] = rng.poisson(1.5 if i in (1, 2, 11, 13, 14) else 0.6, n).astype(float)
    # timedelta features: account age and days since previous use
    account_age = np.round(rng.exponential(120, n))
    df["D1"] = account_age
    df["D2"] = np.where(account_age > 0, account_age, np.nan)
    df["D3"] = np.round(rng.exponential(8, n))
    df["D4"] = np.where(rng.random(n) < 0.7, np.round(rng.exponential(100, n)), np.nan)
    df["D10"] = np.where(rng.random(n) < 0.85, np.round(rng.exponential(90, n)), np.nan)
    df["D15"] = np.where(rng.random(n) < 0.85, np.round(rng.exponential(110, n)), np.nan)
    for m in ("M1", "M2", "M3"):
        df[m] = np.where(rng.random(n) < 0.6, np.where(rng.random(n) < 0.9, "T", "F"), None)
    df["M4"] = np.where(rng.random(n) < 0.5, rng.choice(["M0", "M1", "M2"], n), None)
    for m in ("M5", "M6", "M7", "M8", "M9"):
        df[m] = np.where(rng.random(n) < 0.5, rng.choice(["T", "F"], n), None)
    for i in range(1, 21):
        df[f"V{i}"] = np.where(rng.random(n) < 0.7, rng.poisson(0.4, n), np.nan)
    for i in range(95, 101):
        df[f"V{i}"] = rng.poisson(0.3, n).astype(float)

    # identity information for part of the traffic, mostly product C and H
    has_id = rng.random(n) < np.where(np.isin(product, ["C", "H", "S"]), 0.85, 0.18)
    df["has_identity"] = has_id
    df["DeviceType"] = np.where(has_id, np.where(rng.random(n) < 0.45, "mobile", "desktop"), None)
    df["DeviceInfo"] = np.where(has_id, rng.choice(DEVICES, n), None)

    # --- fraud rules (the only source of any pattern in the demo) ---
    hour_of_day = (df[schema.TIME_COL] % DAY) / 3600
    logit = (
        -6.3
        + pd.Series(product).map(PRODUCT_RISK).to_numpy()
        + df["P_emaildomain"].map(EMAIL_RISK).fillna(0.0).to_numpy()
        + 1.2 * (df[schema.AMOUNT_COL].to_numpy() > 250)
        + 1.3 * (df["DeviceType"].to_numpy() == "mobile")
        + 1.4 * ((hour_of_day.to_numpy() < 5) | (hour_of_day.to_numpy() > 22))
        + 2.0 * (account_age < 3)
        + 0.45 * np.minimum(df["C1"].to_numpy(), 6)
        + 0.8 * (df["card6"].to_numpy() == "credit")
        + rng.normal(0, 0.4, n)
    )
    fraud = rng.random(n) < 1 / (1 + np.exp(-logit))
    # a few compromised cards: once one fraud appears, later uses of that card are risky too
    compromised = rng.choice(np.unique(card), size=max(n_cards // 300, 3), replace=False)
    burst = np.isin(card, compromised) & (rng.random(n) < 0.5)
    df[schema.TARGET_COL] = (fraud | burst).astype(int)
    return df


def _split_identity(df: pd.DataFrame, rng: np.random.Generator, hyphenated: bool) -> pd.DataFrame:
    rows = df.loc[df["has_identity"].astype(bool)]
    ident = pd.DataFrame(np.nan, index=rows.index, columns=schema.IDENTITY_COLS)
    ident[schema.ID_COL] = rows[schema.ID_COL].to_numpy()
    ident["DeviceType"] = rows["DeviceType"].to_numpy()
    ident["DeviceInfo"] = rows["DeviceInfo"].to_numpy()
    k = len(rows)
    ident["id_01"] = -5.0 * rng.integers(0, 10, k)
    ident["id_02"] = np.round(rng.exponential(150_000, k))
    ident["id_05"] = rng.integers(-5, 10, k).astype(float)
    ident["id_06"] = rng.integers(-20, 1, k).astype(float)
    ident["id_12"] = rng.choice(["Found", "NotFound"], k, p=[0.55, 0.45])
    ident["id_15"] = rng.choice(["Found", "New", "Unknown"], k, p=[0.6, 0.3, 0.1])
    ident["id_16"] = rng.choice(["Found", "NotFound"], k, p=[0.6, 0.4])
    ident["id_28"] = rng.choice(["Found", "New"], k, p=[0.6, 0.4])
    ident["id_29"] = rng.choice(["Found", "NotFound"], k, p=[0.6, 0.4])
    ident["id_31"] = rng.choice(["chrome 63.0", "mobile safari 11.0", "edge 16.0", "firefox 57.0"], k)
    ident["id_35"] = rng.choice(["T", "F"], k)
    ident["id_36"] = rng.choice(["T", "F"], k)
    ident["id_37"] = rng.choice(["T", "F"], k)
    ident["id_38"] = rng.choice(["T", "F"], k)
    if hyphenated:
        ident.columns = [c.replace("id_", "id-") if c.startswith("id_") else c for c in ident.columns]
    return ident.reset_index(drop=True)


def write_raw_files(
    raw_dir: Path, n_train: int = 36_000, n_test: int = 9_000, seed: int = SEED
) -> dict[str, int]:
    """Write the five raw files the pipeline expects, all synthetic. Returns row counts."""
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    train = _transactions(n_train, 1, TRAIN_DAYS, 1_000_001, rng)
    test = _transactions(n_test, 1 + TRAIN_DAYS, TEST_DAYS, 1_000_001 + n_train, rng)
    train_ident = _split_identity(train, rng, hyphenated=False)
    test_ident = _split_identity(test, rng, hyphenated=True)
    train[schema.TRAIN_TRANSACTION_COLS].to_csv(raw_dir / "train_transaction.csv", index=False)
    test[schema.TEST_TRANSACTION_COLS].to_csv(raw_dir / "test_transaction.csv", index=False)
    train_ident.to_csv(raw_dir / "train_identity.csv", index=False)
    test_ident.to_csv(raw_dir / "test_identity.csv", index=False)
    pd.DataFrame({schema.ID_COL: test[schema.ID_COL], schema.TARGET_COL: 0.5}).to_csv(
        raw_dir / "sample_submission.csv", index=False
    )
    return {"train": len(train), "test": len(test), "fraud": int(train[schema.TARGET_COL].sum())}
