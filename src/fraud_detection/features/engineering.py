"""Row-level and history (velocity) feature engineering.

Two kinds of features are produced here, and neither uses labels:

* **Row-level** features are a pure function of one transaction's own fields.
* **History** features describe what happened *strictly earlier in time* for the same entity
  key (card, card+address, ...). A transaction at the same second as the current one is not
  "earlier" and is excluded, so the row order inside a second can never leak information.
  Rows whose key has any missing component get NO history features (NaN): incomplete keys are
  never pooled into artificial shared entities.

Fitted transformations (vocabularies, frequency maps, column selection) live in
:mod:`fraud_detection.features.pipeline` and are learned on the training window only.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from fraud_detection.data import schema

SECONDS_PER_DAY = 86_400
_BIG = np.int64(10**10)  # > any TransactionDT + window; keeps (group, time) packed in int64

# ------------------------------------------------------------------------------ keys

#: Entity keys for history features. "uid" is the heuristic proxy customer from Phase 2.
HISTORY_KEYS: dict[str, list[str]] = {
    "card1": ["card1"],
    "card_addr": ["card1", "addr1"],
    "card_email": ["card1", "P_emaildomain"],
    "uid": ["card1", "addr1", "D1_anchor"],
}
HISTORY_WINDOWS: dict[str, int] = {
    "1h": 3_600,
    "24h": SECONDS_PER_DAY,
    "7d": 7 * SECONDS_PER_DAY,
    "30d": 30 * SECONDS_PER_DAY,
}

#: Columns that exist only to build keys or describe time; never model inputs.
NON_MODEL_COLUMNS = frozenset({schema.TIME_COL, "D1_anchor", "day", "week"})


def d1_anchor(df: pd.DataFrame) -> pd.Series:
    """day - D1: approximately the day the card/account was first seen (absolute date).

    Used ONLY as a key component. As a feature it would behave like an absolute timestamp and
    extrapolate across the train/test gap, so it is excluded from model inputs.
    """
    day = df[schema.TIME_COL] // SECONDS_PER_DAY
    return (day - df["D1"]).round()


def entity_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Composite key as a string; NA if ANY component is missing (never pooled)."""
    parts = [df[c] for c in cols]
    complete = np.logical_and.reduce([p.notna().to_numpy() for p in parts])
    as_str = []
    for p in parts:
        if pd.api.types.is_float_dtype(p):
            p = p.round().astype("Int64")
        as_str.append(p.astype(str))
    key = as_str[0]
    for s in as_str[1:]:
        key = key + "|" + s
    return key.where(complete, pd.NA)


# --------------------------------------------------------------------------- history


def _history_for_key(
    key: pd.Series, t: np.ndarray, amount: np.ndarray, windows: dict[str, int]
) -> dict[str, np.ndarray]:
    """Vectorised strictly-past statistics per key. Returns arrays aligned with ``key``."""
    n = len(key)
    # A lifetime count is deliberately NOT returned: it grows with the amount of observable
    # history, so it would drift upward across the time split. Fixed windows are stationary.
    out = {
        name: np.full(n, np.nan, dtype=np.float64)
        for name in [*(f"n_{w}" for w in windows), "secs_since_prev", "amt_ratio_prior_mean"]
    }
    has = key.notna().to_numpy()
    if not has.any():
        return out
    idx = np.flatnonzero(has)
    codes = pd.factorize(key.to_numpy()[has])[0].astype(np.int64)
    tt = t[has].astype(np.int64)
    aa = amount[has].astype(np.float64)
    order = np.lexsort((tt, codes))
    c_s, t_s, a_s = codes[order], tt[order], aa[order]
    comb = c_s * _BIG + t_s
    g_start = np.searchsorted(comb, c_s * _BIG, side="left")
    now = np.searchsorted(comb, comb, side="left")  # first row of this key at time >= t
    n_prior = (now - g_start).astype(np.float64)
    res: dict[str, np.ndarray] = {}
    for name, w in windows.items():
        lo = np.maximum(np.searchsorted(comb, comb - w, side="left"), g_start)
        res[f"n_{name}"] = (now - lo).astype(np.float64)
    prev = now - 1
    has_prev = n_prior > 0
    secs = np.full(len(comb), np.nan)
    secs[has_prev] = t_s[has_prev] - t_s[prev[has_prev]]
    res["secs_since_prev"] = secs
    cs = np.concatenate([[0.0], np.cumsum(a_s)])
    prior_sum = cs[now] - cs[g_start]
    ratio = np.full(len(comb), np.nan)
    ratio[has_prev] = a_s[has_prev] / (prior_sum[has_prev] / n_prior[has_prev])
    res["amt_ratio_prior_mean"] = ratio
    target = idx[order]
    for name, arr in res.items():
        out[name][target] = arr
    return out


def history_features(
    df: pd.DataFrame, keys: dict[str, list[str]] | None = None, windows: dict[str, int] | None = None
) -> pd.DataFrame:
    """History features for every row of ``df``, using only rows of ``df`` strictly earlier in time.

    ``df`` must contain every transaction that would be known at scoring time (e.g. the whole
    labelled history); labels are never read.
    """
    keys = keys or HISTORY_KEYS
    windows = windows or HISTORY_WINDOWS
    work = df
    if "D1_anchor" not in work.columns and any("D1_anchor" in v for v in keys.values()):
        work = work.assign(D1_anchor=d1_anchor(work))
    t = work[schema.TIME_COL].to_numpy()
    amt = work[schema.AMOUNT_COL].to_numpy()
    cols = {}
    for kname, kcols in keys.items():
        h = _history_for_key(entity_key(work, kcols), t, amt, windows)
        for stat, arr in h.items():
            cols[f"hist_{kname}_{stat}"] = arr.astype(np.float32)
    return pd.DataFrame(cols, index=df.index)


# ---------------------------------------------------------------------------- row level

_PROVIDERS = {
    "google": ("gmail", "googlemail"),
    "microsoft": ("hotmail", "outlook", "live", "msn"),
    "yahoo": ("yahoo", "ymail", "rocketmail"),
    "apple": ("icloud", "me.com", "mac.com"),
    "aol": ("aol", "aim.com"),
    "isp_us": (
        "comcast",
        "att.net",
        "verizon",
        "sbcglobal",
        "bellsouth",
        "cox.net",
        "charter",
        "optonline",
        "earthlink",
        "centurylink",
        "frontier",
        "windstream",
        "twc.com",
        "roadrunner",
        "embarqmail",
        "cfl.rr",
        "sc.rr",
        "q.com",
        "netzero",
        "juno",
        "suddenlink",
        "cableone",
        "frontiernet",
        "servicios-ta",
        "prodigy",
    ),
    "anonymous": ("anonymous",),
    "protonmail": ("protonmail",),
}


def email_provider(domain: pd.Series) -> pd.Series:
    d = domain.astype("string").str.lower()
    out = pd.Series(pd.NA, index=domain.index, dtype="string")
    known = pd.Series(False, index=domain.index)
    for prov, pats in _PROVIDERS.items():
        m = d.str.contains("|".join(re.escape(p) for p in pats), na=False) & ~known
        out[m] = prov
        known |= m
    out[d.notna() & ~known] = "other"
    return out


def email_suffix(domain: pd.Series) -> pd.Series:
    """Country/generic suffix after the provider name, e.g. 'com', 'com.mx', 'es'."""
    d = domain.astype("string").str.lower()
    return d.str.split(".", n=1).str[1].astype("string")


_OS = [
    ("windows", "windows"),
    ("ios", "ios"),
    ("mac", "mac"),
    ("android", "android"),
    ("linux", "linux"),
    ("func", "other"),
    ("other", "other"),
]
_BROWSER = [
    ("samsung", "samsung"),
    ("chrome", "chrome"),
    ("safari", "safari"),
    ("firefox", "firefox"),
    ("edge", "edge"),
    ("ie ", "ie"),
    ("ie", "ie"),
    ("opera", "opera"),
    ("android", "android_webview"),
    ("mobile safari", "safari"),
]
_DEVICE = [
    ("windows", "windows"),
    ("ios", "ios"),
    ("macos", "mac"),
    ("mac", "mac"),
    ("trident", "windows"),
    ("rv:", "windows_rv"),
    ("sm-", "samsung"),
    ("samsung", "samsung"),
    ("gt-", "samsung"),
    ("moto", "motorola"),
    ("xt", "motorola"),
    ("lg", "lg"),
    ("huawei", "huawei"),
    ("ale-", "huawei"),
    ("htc", "htc"),
    ("linux", "linux"),
    ("pixel", "google"),
    ("nexus", "google"),
    ("redmi", "xiaomi"),
    ("mi ", "xiaomi"),
    ("lenovo", "lenovo"),
    ("zte", "zte"),
    ("blade", "zte"),
    ("ilium", "lanix"),
    ("hisense", "hisense"),
    ("alcatel", "alcatel"),
    ("one touch", "alcatel"),
]


def _family(s: pd.Series, rules: list[tuple[str, str]]) -> pd.Series:
    """Map free-text device/browser strings to a family by first matching substring.

    Families drop the version number on purpose: versions churn (browser versions shift
    strongly between training and the test period) while the family is stable.
    """
    low = s.astype("string").str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="string")
    done = pd.Series(False, index=s.index)
    for pat, fam in rules:
        m = low.str.contains(pat, regex=False, na=False) & ~done
        out[m] = fam
        done |= m
    out[low.notna() & ~done] = "other"
    return out


def row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-transaction features computed only from the row's own values."""
    out = pd.DataFrame(index=df.index)
    amt = df[schema.AMOUNT_COL].astype("float64")
    out["amt_log1p"] = np.log1p(amt)
    milli = np.round(amt * 1000).astype("int64")
    out["amt_cents"] = (milli % 1000) / 1000.0
    out["amt_decimals"] = np.select([milli % 1000 == 0, milli % 10 == 0], [0, 2], 3).astype(np.float32)
    t = df[schema.TIME_COL].astype("int64")
    hour = (t // 3600) % 24
    out["rel_hour"] = hour
    out["rel_weekday"] = (t // SECONDS_PER_DAY) % 7
    out["rel_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["rel_hour_cos"] = np.cos(2 * np.pi * hour / 24)

    out["P_email_provider"] = email_provider(df["P_emaildomain"])
    out["R_email_provider"] = email_provider(df["R_emaildomain"])
    out["P_email_suffix"] = email_suffix(df["P_emaildomain"])
    out["R_email_suffix"] = email_suffix(df["R_emaildomain"])
    both = df["P_emaildomain"].notna() & df["R_emaildomain"].notna()
    out["email_P_equals_R"] = np.where(
        both, (df["P_emaildomain"] == df["R_emaildomain"]).astype(float), np.nan
    )

    tf = [c for c in schema.M_COLS if c != "M4"]
    m = df[tf]
    out["M_n_true"] = (m == "T").sum(axis=1)
    out["M_n_false"] = (m == "F").sum(axis=1)
    out["M_n_missing"] = df[schema.M_COLS].isna().sum(axis=1)

    out["os_family"] = _family(df["id_30"], _OS)
    out["browser_family"] = _family(df["id_31"], _BROWSER)
    out["device_family"] = _family(df["DeviceInfo"], _DEVICE)
    res = df["id_33"].astype("string").str.extract(r"^(\d+)x(\d+)$").astype("float64")
    out["screen_area"] = res[0] * res[1]

    for fam, cols in (("V", schema.V_COLS), ("D", schema.D_COLS), ("id", schema.IDENTITY_ID_COLS)):
        out[f"miss_n_{fam}"] = df[cols].isna().sum(axis=1)
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns + row-level + history features, in the frame's original row order."""
    return pd.concat([df, row_features(df), history_features(df)], axis=1)
