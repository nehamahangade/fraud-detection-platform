"""Feature registry: every model input matches exactly one documented spec.

Each spec states the definition, the rationale (with the Phase 2 evidence where relevant),
whether the value is available at scoring time, and its leakage assessment. A unit test
asserts that every column produced by ``FeatureBuilder`` matches exactly one spec, and
``render_catalog`` builds the feature catalog from this file (written to
reports/feature_catalog.md by the experiment; docs/feature_catalog.md is the public copy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    pattern: str  # full-match regex over output column names
    kind: str  # raw | row-level | history | fitted
    definition: str
    rationale: str
    available_at_scoring: str
    leakage: str

    def matches(self, column: str) -> bool:
        return re.fullmatch(self.pattern, column) is not None


_SCORING_ROW = "Yes: computed from the transaction's own fields."
_NO_LEAK_ROW = "None: uses no label and no other transaction."

SPECS: list[FeatureSpec] = [
    # ----------------------------------------------------------------------------- raw
    FeatureSpec(
        "Transaction amount",
        r"TransactionAmt",
        "raw",
        "Payment amount in USD.",
        "Fraud rate varies non-monotonically across amount deciles.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Card fields",
        r"card[1-6]",
        "raw",
        "Masked card attributes. card1/2/3/5 are numeric identifiers kept as numbers for "
        "trees; card4/card6 (network, type) are coded categories.",
        "Fraud rates differ by card type and network.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Address fields",
        r"addr[12]",
        "raw",
        "Masked billing region (addr1) and country (addr2).",
        "Missing address is concentrated in one product code (ProductCD C).",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Distances",
        r"dist[12]",
        "raw",
        "Masked distances between address/location pairs.",
        "Provider-supplied risk signal; heavily missing.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Counting features",
        r"C\d+",
        "raw",
        "Masked counts (e.g. addresses linked to the card).",
        "Strong signal; highly collinear (many pairs |r| >= 0.95) but kept: trees tolerate it "
        "and there are only 14.",
        "Yes: supplied with the transaction.",
        "Low: provider-computed counts. Their exact look-back is undisclosed, so they could "
        "include activity the provider observed after the transaction; Phase 2 found no "
        "single feature with AUC near 1, which bounds the risk.",
    ),
    FeatureSpec(
        "Timedelta features",
        r"D\d+",
        "raw",
        "Masked time deltas in days (e.g. days since previous transaction). Raw relative values only.",
        "Among the strongest single raw features in the univariate screen.",
        "Yes: supplied with the transaction.",
        "Low: relative deltas. A few negative values exist in some columns. The "
        "absolute anchor day - D1 is NOT a feature (it behaves like a timestamp).",
    ),
    FeatureSpec(
        "Match flags",
        r"M[1-9]",
        "raw",
        "T/F match checks (M4: M0/M1/M2), coded as categories.",
        "Fraud rates differ when M1-M3 are missing and across M4 values.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Vesta features",
        r"V\d+",
        "raw",
        "Masked provider-engineered features, after training-window de-duplication.",
        "Include some of the strongest single features; many pairs are near-duplicates.",
        "Yes: supplied with the transaction.",
        "Low, same caveat as C: undisclosed construction; no near-perfect single feature.",
    ),
    FeatureSpec(
        "Identity fields",
        r"id_\d\d",
        "raw",
        "Masked network/device attributes; numeric ones as numbers, string ones coded.",
        "Present only for a minority of rows and never for ProductCD W.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Product / device / email raw categoricals",
        r"ProductCD|DeviceType|DeviceInfo|P_emaildomain|R_emaildomain",
        "raw",
        "Coded categories (training-window vocabulary).",
        "Fraud rates differ by product code and device type.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Identity available",
        r"has_identity",
        "row-level",
        "1 if an identity record exists for the transaction.",
        "Fraud rate differs with identity presence, but it is largely a product indicator "
        "(W never has identity).",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    # ------------------------------------------------------------------------ row-level
    FeatureSpec(
        "Log amount",
        r"amt_log1p",
        "row-level",
        "log(1 + TransactionAmt).",
        "Compresses the heavy right tail for the linear model; trees are invariant.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Amount cents",
        r"amt_cents",
        "row-level",
        "Fractional part of the amount.",
        "Price-point patterns (e.g. .95, .00) differ between merchants and fraud.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Amount decimals",
        r"amt_decimals",
        "row-level",
        "0 = whole amount, 2 = two decimals, 3 = more than two (e.g. currency conversion).",
        "More than two decimals goes with a higher fraud rate, but only in ProductCD C: largely a "
        "product proxy.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Relative hour",
        r"rel_hour(_sin|_cos)?",
        "row-level",
        "(TransactionDT // 3600) mod 24, plus its sine/cosine. Offset to clock time unknown.",
        "Fraud rate peaks in the low-volume hours.",
        _SCORING_ROW,
        "None: a cyclic position, not an absolute time (cannot extrapolate across the gap).",
    ),
    FeatureSpec(
        "Relative weekday",
        r"rel_weekday",
        "row-level",
        "(TransactionDT // 86400) mod 7.",
        "Weak signal, kept for completeness.",
        _SCORING_ROW,
        "None: cyclic.",
    ),
    FeatureSpec(
        "Email provider / suffix",
        r"[PR]_email_(provider|suffix)",
        "row-level",
        "Provider family (google, microsoft, yahoo, apple, aol, US ISP, anonymous, other) and "
        "the domain suffix (com, com.mx, ...).",
        "Groups rare domains of the same provider; risk differs by provider.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Purchaser = recipient email",
        r"email_P_equals_R",
        "row-level",
        "1 if purchaser and recipient domains are equal, NaN if either is missing.",
        "Gift/third-party purchases differ in risk.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Match-flag counts",
        r"M_n_(true|false|missing)",
        "row-level",
        "Number of T, F and missing values across the match flags.",
        "Summarises 9 flags that are missing together in blocks.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Device / OS / browser family",
        r"(os|browser|device)_family",
        "row-level",
        "Version-free family parsed from id_30, id_31 and DeviceInfo.",
        "Versions churn (browser versions shift strongly between training and the test period); "
        "families are stable.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Screen area",
        r"screen_area",
        "row-level",
        "Width × height parsed from id_33.",
        "Collapses hundreds of resolution strings into one magnitude.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    FeatureSpec(
        "Missing counts",
        r"miss_n_(V|D|id)",
        "row-level",
        "Number of missing V, D and identity fields in the row.",
        "Missingness is structured and predictive.",
        _SCORING_ROW,
        _NO_LEAK_ROW,
    ),
    # -------------------------------------------------------------------------- history
    FeatureSpec(
        "Velocity counts",
        r"hist_(card1|card_addr|card_email|uid)_n_(1h|24h|7d|30d)",
        "history",
        "Number of transactions with the same key strictly earlier in time, within the "
        "window. Keys: card1; card1+addr1; card1+P_emaildomain; uid = card1+addr1+(day-D1). "
        "NaN when any key component is missing.",
        "Bursts of activity on one card/customer are a classic fraud pattern; labels "
        "cluster within entities (Phase 2: most rows of an affected entity are fraud).",
        "Yes: needs the scorer to keep transaction history per key (no labels).",
        "No target leakage (labels unused). No future leakage: same-second and later rows "
        "excluded. Truncated for the first 30 days of history (counts start at zero); for "
        "the Kaggle test period the 30-day gap means the windows see no gap-period rows.",
    ),
    FeatureSpec(
        "Time since previous",
        r"hist_(card1|card_addr|card_email|uid)_secs_since_prev",
        "history",
        "Seconds since the previous strictly-earlier transaction with the same key.",
        "Rapid repeat use is a velocity signal.",
        "Yes: needs per-key history.",
        "None: past only. Across the Kaggle 30-day gap values are inflated (no gap history).",
    ),
    FeatureSpec(
        "Amount vs history",
        r"hist_(card1|card_addr|card_email|uid)_amt_ratio_prior_mean",
        "history",
        "Amount divided by the mean amount of all strictly-earlier transactions with the key.",
        "Unusual amount for this card/customer.",
        "Yes: needs per-key history.",
        "None: past only.",
    ),
    # --------------------------------------------------------------------------- fitted
    FeatureSpec(
        "Frequency encodings",
        r"freq_.+",
        "fitted",
        "Share of TRAINING-WINDOW rows with this value (0 if unseen in training; NaN if missing).",
        "Rare cards, devices and domains carry different risk; avoids one-hot explosion "
        "for the many distinct card1 values.",
        "Yes: a lookup table saved with the pipeline.",
        "None: fitted on training rows only, never on validation/holdout/test.",
    ),
    FeatureSpec(
        "Missing-block indicators",
        r"miss_block_\d\d",
        "fitted",
        "1 if a block of columns that are missing together (learned on the training window) "
        "is missing for this row.",
        "The 339 V columns share a small number of missingness patterns; "
        "missingness shifts train → test, so the model sees it explicitly.",
        "Yes.",
        "None: block membership fitted on training rows only.",
    ),
]

ENGINEERED_KINDS = ("row-level", "history", "fitted")


def match_spec(column: str) -> list[FeatureSpec]:
    return [s for s in SPECS if s.matches(column)]


def catalog_frame(columns: list[str]):
    import pandas as pd

    rows = []
    for c in columns:
        m = match_spec(c)
        rows.append(
            {
                "feature": c,
                "spec": m[0].name if len(m) == 1 else f"<{len(m)} matches>",
                "kind": m[0].kind if m else None,
            }
        )
    return pd.DataFrame(rows)


def render_catalog(columns: list[str], dropped: dict[str, str]) -> str:
    import pandas as pd

    cf = catalog_frame(columns)
    counts = cf.groupby("spec").size()
    lines = [
        "# Feature catalog (generated)",
        "",
        "Generated from `fraud_detection.features.definitions` and the fitted `FeatureBuilder` by "
        "`python -m fraud_detection.models.experiment`. Every model input matches exactly one spec "
        "(enforced by `tests/unit/test_features.py`).",
        "",
        f"**{len(columns)} model inputs**; {len(dropped)} candidate columns dropped "
        "by training-window rules.",
        "",
    ]
    for kind in ("raw", *ENGINEERED_KINDS):
        lines += [f"## {kind.capitalize()} features", ""]
        for s in [s for s in SPECS if s.kind == kind]:
            n = int(counts.get(s.name, 0))
            lines += [
                f"### {s.name}  ·  `{s.pattern}`  ·  {n} column(s)",
                "",
                f"- **Definition:** {s.definition}",
                f"- **Rationale:** {s.rationale}",
                f"- **Available at scoring time:** {s.available_at_scoring}",
                f"- **Leakage assessment:** {s.leakage}",
                "",
            ]
    reasons = pd.Series(dropped, dtype="object")
    lines += ["## Dropped columns (training-window rules)", "", "| Column | Reason |", "|---|---|"]
    lines += [f"| {c} | {r} |" for c, r in reasons.sort_index().items()]
    lines.append("")
    return "\n".join(lines)
