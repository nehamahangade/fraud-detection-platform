"""Display labels for model inputs: one place, presentation only.

The model, SHAP values, API payloads, stored reason codes and every data step keep the original
column names. This module only turns those names into labels a reader outside the project can
follow, plus a short note that keeps the original name visible.

Rules:
- Fields with a documented meaning get a plain label ("TransactionAmt" -> "Transaction Amount").
- Fields the data provider masked (C, D, M, V, id, dist and the card/address codes) are labelled
  as anonymized, with their number. Each note quotes only the provider's published description
  of the whole group; no meaning is assigned to an individual masked column.
- id_30, id_31 and id_33 hold readable operating-system, browser and screen-size strings, so
  labels for those name what the values show and still say the field is anonymized.
"""

from __future__ import annotations

import re
from functools import lru_cache

# ------------------------------------------------------------------ named fields

_NAMED: dict[str, str] = {
    "TransactionAmt": "Transaction Amount",
    "amt_log1p": "Transaction Amount (Log Scale)",
    "amt_cents": "Amount Cents",
    "amt_decimals": "Amount Decimal Places",
    "ProductCD": "Product Code",
    "card1": "Card 1 (Anonymized)",
    "card2": "Card 2 (Anonymized)",
    "card3": "Card 3 (Anonymized)",
    "card4": "Card Network",
    "card5": "Card 5 (Anonymized)",
    "card6": "Card Type",
    "addr1": "Billing Region (Anonymized)",
    "addr2": "Billing Country (Anonymized)",
    "P_emaildomain": "Purchaser Email Domain",
    "R_emaildomain": "Recipient Email Domain",
    "P_email_provider": "Purchaser Email Provider",
    "R_email_provider": "Recipient Email Provider",
    "P_email_suffix": "Purchaser Email Country Suffix",
    "R_email_suffix": "Recipient Email Country Suffix",
    "email_P_equals_R": "Purchaser and Recipient Email Match",
    "DeviceType": "Device Type",
    "DeviceInfo": "Device Model",
    "has_identity": "Identity Data Present",
    "rel_hour": "Hour of Day",
    "rel_hour_sin": "Hour of Day (Cyclical Sine)",
    "rel_hour_cos": "Hour of Day (Cyclical Cosine)",
    "rel_weekday": "Day of Week",
    "M_n_true": "Match Checks Passed",
    "M_n_false": "Match Checks Failed",
    "M_n_missing": "Match Checks Not Performed",
    "os_family": "Operating System Family",
    "browser_family": "Browser Family",
    "device_family": "Device Family",
    "screen_area": "Screen Resolution Area",
    "miss_n_V": "Missing Vesta Signals (Count)",
    "miss_n_D": "Missing Time-Delta Signals (Count)",
    "miss_n_id": "Missing Identity Fields (Count)",
    "id_30": "Operating System Version (Anonymized Identity Field 30)",
    "id_31": "Browser Version (Anonymized Identity Field 31)",
    "id_33": "Screen Resolution (Anonymized Identity Field 33)",
    "TransactionDT": "Transaction Time (Relative Seconds)",
}

# Short subject used inside frequency labels: "Card 1 Transaction Frequency".
_FREQ_SUBJECT: dict[str, str] = {
    "card1": "Card 1",
    "card2": "Card 2",
    "card3": "Card 3",
    "card5": "Card 5",
    "addr1": "Address",
    "P_emaildomain": "Purchaser Email Domain",
    "R_emaildomain": "Recipient Email Domain",
    "DeviceInfo": "Device Model",
    "id_30": "Operating System Version",
    "id_31": "Browser Version",
    "id_33": "Screen Resolution",
    "device_family": "Device Family",
}

_HIST_KEY = {
    "card1": "Card",
    "card_addr": "Card–Address",
    "card_email": "Card–Email",
    "uid": "Approximate Customer Profile",
}
_HIST_WINDOW = {"1h": "1 Hour", "24h": "24 Hours", "7d": "7 Days", "30d": "30 Days"}

# Inputs that describe the same thing and are merged into one reason code.
_REASON_ALIAS = {"amt_log1p": "TransactionAmt", "rel_hour_sin": "rel_hour", "rel_hour_cos": "rel_hour"}

# ------------------------------------------------------------- masked families

# (pattern, label template, provider's published description of the whole group)
_MASKED: list[tuple[str, str, str]] = [
    (
        r"C(\d+)",
        "Anonymized Transaction Signal {n}",
        "Counts, such as how many addresses are found to be associated with the payment card",
    ),
    (
        r"D(\d+)",
        "Anonymized Time-Delta Signal {n}",
        "Time deltas, such as days since the previous transaction",
    ),
    (
        r"M(\d+)",
        "Anonymized Match Signal {n}",
        "Match flags, such as whether names on the card and address match",
    ),
    (
        r"V(\d+)",
        "Anonymized Vesta Signal {n}",
        "Features engineered by Vesta, including ranking, counting and other entity relations",
    ),
    (r"id_(\d\d)", "Anonymized Identity Signal {n}", "Network, connection, device and browser attributes"),
    (
        r"dist(\d)",
        "Anonymized Distance {n}",
        "Distances, such as between billing address, mailing address, zip code or IP location",
    ),
]
_MASKED_NAMED = {
    "card1": "Payment card information, such as card type, category, issuing bank and country",
    "card2": "Payment card information, such as card type, category, issuing bank and country",
    "card3": "Payment card information, such as card type, category, issuing bank and country",
    "card5": "Payment card information, such as card type, category, issuing bank and country",
    "addr1": "The provider describes addr1 as billing region; the codes themselves are masked",
    "addr2": "The provider describes addr2 as billing country; the codes themselves are masked",
    "id_30": "Identity field; the values are operating-system strings such as 'Windows 10'",
    "id_31": "Identity field; the values are browser strings such as 'chrome 63.0'",
    "id_33": "Identity field; the values are screen sizes such as '1920x1080'",
}


def _masked_match(feature: str) -> tuple[str, str] | None:
    for pattern, template, group in _MASKED:
        if m := re.fullmatch(pattern, feature):
            return template.format(n=int(m[1])), group
    return None


@lru_cache(maxsize=8192)
def feature_label(feature: str) -> str:
    """Human-readable label for a model input or raw column. Unknown names are returned unchanged."""
    if feature in _NAMED:
        return _NAMED[feature]
    if m := re.fullmatch(r"freq_(.+)", feature):
        subject = _FREQ_SUBJECT.get(m[1]) or feature_label(m[1])
        return f"{subject} Transaction Frequency"
    if m := re.fullmatch(r"hist_(card1|card_addr|card_email|uid)_n_(1h|24h|7d|30d)", feature):
        return f"Historical {_HIST_KEY[m[1]]} Transactions (Previous {_HIST_WINDOW[m[2]]})"
    if m := re.fullmatch(r"hist_(card1|card_addr|card_email|uid)_secs_since_prev", feature):
        return f"Time Since Previous {_HIST_KEY[m[1]]} Transaction"
    if m := re.fullmatch(r"hist_(card1|card_addr|card_email|uid)_amt_ratio_prior_mean", feature):
        return f"Historical {_HIST_KEY[m[1]]} Amount Ratio"
    if m := re.fullmatch(r"miss_block_(\d\d)", feature):
        return f"Missing-Data Pattern {m[1]}"
    if hit := _masked_match(feature):
        return hit[0]
    return feature


def is_anonymized(feature: str) -> bool:
    """True when the provider masked the field's meaning (for freq_*, the underlying field)."""
    base = feature[5:] if feature.startswith("freq_") else feature
    return base in _MASKED_NAMED or _masked_match(base) is not None


def anonymized_note(feature: str) -> str | None:
    """The provider's published description of the group a masked field belongs to, if any."""
    freq = feature.startswith("freq_")
    base = feature[5:] if freq else feature
    if base in _MASKED_NAMED:
        note = _MASKED_NAMED[base] + "."
    elif hit := _masked_match(base):
        note = f"{hit[1]}. The meaning of this individual column is not disclosed by the data provider."
    else:
        return None
    if freq:
        return f"Share of training transactions with the same {base} value. About {base}: {note}"
    return note


def reason_label(feature: str) -> str:
    """Label for a merged reason code (the amount and the hour each appear once)."""
    return feature_label(_REASON_ALIAS.get(feature, feature))


def reason_technical(feature: str) -> str:
    """Original column name(s) behind a merged reason code."""
    base = _REASON_ALIAS.get(feature, feature)
    members = [base] + [k for k, v in _REASON_ALIAS.items() if v == base]
    return " + ".join(members)


def label_map(features) -> dict[str, str]:
    return {f: feature_label(f) for f in features}


def with_technical(feature: str) -> str:
    """ "Label (original_name)" for places with room for both, such as hover text and tables."""
    label = feature_label(feature)
    return label if label == feature else f"{label} ({feature})"
