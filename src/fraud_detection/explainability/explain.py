"""TreeSHAP explanations for the persisted gradient-boosted model, plus investigator reason codes.

What a contribution means
-------------------------
For one transaction, each feature's SHAP value is how much that feature moved the model's raw
score (log-odds of the *uncalibrated* booster) away from the model's average score. Values add
up exactly: ``base + sum(contributions) = raw margin``. The calibrated probability shown to
investigators is a monotone function of that margin, so a feature that raises the margin also
raises the displayed probability. It does not raise it by a fixed number of points, though.

What a contribution does NOT mean
---------------------------------
* It is an attribution of the model's output, not a cause of fraud. Changing a feature in the
  real world need not change fraud risk.
* Correlated features share credit in a way that depends on the trees. Several V columns can
  carry the same signal, so their individual values should be read as a family (see
  ``family_contributions``).
* A contribution can come from a value being *missing*. Missingness is informative here,
  because identity fields exist only for some products and devices. It doesn't mean
  the data is wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb

from fraud_detection.features.definitions import match_spec

# ------------------------------------------------------------------------- values


def _model_input(pipeline, X: pd.DataFrame) -> tuple[object, pd.DataFrame]:
    """Apply every non-sampler step before the classifier, return (classifier, matrix)."""
    Xt = X
    for _, step in pipeline.steps[:-1]:
        if hasattr(step, "fit_resample") and not hasattr(step, "transform"):
            continue  # resamplers act only during fit
        Xt = step.transform(Xt)
    return pipeline.steps[-1][1], Xt


def _iteration_range(clf) -> tuple[int, int]:
    best = getattr(clf, "best_iteration", None)
    if best is None:
        return (0, 0)  # 0, 0 = all trees
    return (0, int(best) + 1)


@dataclass
class Explanation:
    """SHAP values (log-odds) for model-input rows."""

    values: pd.DataFrame  # rows x features
    base: np.ndarray  # expected raw margin (same for every row)
    margin: np.ndarray  # raw model output in log-odds
    X: pd.DataFrame  # model input that was explained

    def check_additivity(self, atol: float = 1e-3) -> float:
        err = np.abs(self.base + self.values.sum(axis=1).to_numpy() - self.margin).max()
        if err > atol:
            raise AssertionError(f"SHAP values do not add up to the margin (max error {err:.2e})")
        return float(err)


def tree_shap(pipeline, X: pd.DataFrame) -> Explanation:
    """Exact TreeSHAP via XGBoost's native ``pred_contribs`` on the trees the model actually uses."""
    clf, Xt = _model_input(pipeline, X)
    if not isinstance(clf, xgb.XGBClassifier):
        raise TypeError(f"tree_shap supports XGBoost classifiers, got {type(clf).__name__}")
    booster = clf.get_booster()
    rng = _iteration_range(clf)
    dm = xgb.DMatrix(Xt, missing=np.nan, feature_names=list(Xt.columns))
    contrib = booster.predict(dm, pred_contribs=True, iteration_range=rng)
    margin = booster.predict(dm, output_margin=True, iteration_range=rng)
    values = pd.DataFrame(contrib[:, :-1], index=X.index, columns=list(Xt.columns))
    return Explanation(values=values, base=contrib[:, -1], margin=margin, X=Xt)


# ----------------------------------------------------------------------- families


@lru_cache(maxsize=4096)
def family_of(feature: str) -> str:
    specs = match_spec(feature)
    return specs[0].name if specs else "Undocumented"


def family_contributions(values: pd.DataFrame) -> pd.DataFrame:
    """Sum SHAP values within each documented feature family (rows x families).

    Within-family sums are the honest unit for correlated, masked features (V, C, D, id):
    the split of credit between near-duplicate columns is not meaningful on its own.
    """
    fam = pd.Series({c: family_of(c) for c in values.columns})
    return values.T.groupby(fam).sum().T


def global_importance(values: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature, with its family and share of the total."""
    imp = values.abs().mean().rename("mean_abs_shap").to_frame()
    imp["family"] = [family_of(c) for c in imp.index]
    imp["share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    return imp.sort_values("mean_abs_shap", ascending=False).rename_axis("feature").reset_index()


def global_family_importance(values: pd.DataFrame) -> pd.DataFrame:
    """Mean |sum of SHAP within family|: how much each family moves individual scores."""
    fam = family_contributions(values)
    imp = fam.abs().mean().rename("mean_abs_shap").to_frame()
    imp["share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    return imp.sort_values("mean_abs_shap", ascending=False).rename_axis("family").reset_index()


def missingness_share(values: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Per feature: share of its total |SHAP| that occurs on rows where the value is missing."""
    absv = values.abs()
    miss = X[values.columns].isna()
    total = absv.sum()
    out = pd.DataFrame(
        {
            "missing_rate": miss.mean(),
            "abs_shap_when_missing": absv.where(miss, 0).sum() / total.replace(0, np.nan),
            "mean_shap_when_missing": values.where(miss).mean(),
            "mean_shap_when_present": values.where(~miss).mean(),
        }
    )
    return out.rename_axis("feature").reset_index()


# --------------------------------------------------------------------- reason codes

_CARD = {
    "card4": "Card network",
    "card6": "Card type (debit/credit)",
    "card1": "Card identifier field card1 (masked)",
    "card2": "Card identifier field card2 (masked)",
    "card3": "Card field card3 (masked; largely issuing-country related)",
    "card5": "Card field card5 (masked)",
}
_SIMPLE = {
    "TransactionAmt": "Transaction amount",
    "amt_log1p": "Transaction amount",
    "amt_cents": "Cents part of the amount",
    "amt_decimals": "Number of decimal places in the amount",
    "addr1": "Billing region code (addr1, masked)",
    "addr2": "Billing country code (addr2, masked)",
    "ProductCD": "Product code",
    "DeviceType": "Device type",
    "DeviceInfo": "Device model / operating system",
    "P_emaildomain": "Purchaser email domain",
    "R_emaildomain": "Recipient email domain",
    "P_email_provider": "Purchaser email provider",
    "R_email_provider": "Recipient email provider",
    "P_email_suffix": "Purchaser email country suffix",
    "R_email_suffix": "Recipient email country suffix",
    "email_P_equals_R": "Purchaser and recipient emails are the same",
    "has_identity": "Device/identity data was supplied",
    "rel_hour": "Hour of day (relative clock; true time zone unknown)",
    "rel_hour_sin": "Hour of day (relative clock; true time zone unknown)",
    "rel_hour_cos": "Hour of day (relative clock; true time zone unknown)",
    "rel_weekday": "Day of week (relative; true calendar unknown)",
    "M_n_true": "Number of match checks that passed",
    "M_n_false": "Number of match checks that failed",
    "M_n_missing": "Number of match checks not performed",
    "os_family": "Operating system family",
    "browser_family": "Browser family",
    "device_family": "Device family",
    "screen_area": "Screen resolution (pixel area)",
    "miss_n_V": "Number of missing Vesta (V) fields",
    "miss_n_D": "Number of missing time-delta (D) fields",
    "miss_n_id": "Number of missing identity fields",
}
_KEY_TEXT = {
    "card1": "this card",
    "card_addr": "this card + billing region",
    "card_email": "this card + purchaser email domain",
    "uid": "this approximate customer profile (card + region + account-start day)",
}
_WIN_TEXT = {"1h": "hour", "24h": "24 hours", "7d": "7 days", "30d": "30 days"}


def describe_feature(feature: str) -> str:
    """Plain-language name for a model input. Masked fields are labelled as masked, never guessed."""
    if feature in _SIMPLE:
        return _SIMPLE[feature]
    if feature in _CARD:
        return _CARD[feature]
    if m := re.fullmatch(r"hist_(card1|card_addr|card_email|uid)_n_(1h|24h|7d|30d)", feature):
        return f"Earlier transactions on {_KEY_TEXT[m[1]]} in the previous {_WIN_TEXT[m[2]]}"
    if m := re.fullmatch(r"hist_(card1|card_addr|card_email|uid)_secs_since_prev", feature):
        return f"Time since the previous transaction on {_KEY_TEXT[m[1]]}"
    if m := re.fullmatch(r"hist_(card1|card_addr|card_email|uid)_amt_ratio_prior_mean", feature):
        return f"Amount compared with the average earlier amount on {_KEY_TEXT[m[1]]}"
    if m := re.fullmatch(r"freq_(.+)", feature):
        return f"How common this {describe_feature(m[1]).split(' (')[0].lower()} is"
    if m := re.fullmatch(r"miss_block_(\d\d)", feature):
        return f"Missing-data pattern {m[1]} (a group of fields that are absent together)"
    if m := re.fullmatch(r"C(\d+)", feature):
        return f"Count feature C{m[1]} (masked by the data provider)"
    if m := re.fullmatch(r"D(\d+)", feature):
        return f"Time-delta feature D{m[1]} (days; masked by the data provider)"
    if m := re.fullmatch(r"M(\d)", feature):
        return f"Match check M{m[1]} (masked by the data provider)"
    if m := re.fullmatch(r"V(\d+)", feature):
        return f"Vesta engineered feature V{m[1]} (meaning not disclosed)"
    if m := re.fullmatch(r"id_(\d\d)", feature):
        return f"Identity/device signal id_{m[1]} (masked by the data provider)"
    if m := re.fullmatch(r"dist(\d)", feature):
        return f"Distance field dist{m[1]} (masked by the data provider)"
    return feature


def _display_value(feature: str, model_value, display_row: pd.Series | None) -> str:
    source = {"amt_log1p": "TransactionAmt", "rel_hour_sin": "rel_hour", "rel_hour_cos": "rel_hour"}.get(
        feature, feature
    )
    raw = display_row.get(source) if display_row is not None and source in display_row.index else model_value
    if raw is None or (np.ndim(raw) == 0 and pd.isna(raw)):
        return "missing"
    if source == "TransactionAmt":
        return f"{float(raw):,.2f}"
    if feature.endswith("_secs_since_prev"):
        s = float(raw)
        return f"{s / 3600:.1f} h" if s < 2 * 86400 else f"{s / 86400:.1f} days"
    if feature.endswith("_amt_ratio_prior_mean"):
        return f"{float(raw):.2f}× the earlier average"
    if source == "rel_hour":
        return f"{float(raw):.0f}:00 (relative clock)"
    if feature.startswith("freq_"):
        return f"{float(raw):.2%} of training transactions"
    if isinstance(raw, (float, np.floating)):
        return f"{float(raw):g}"
    return str(raw)


def _strength(v: float) -> str:
    a = abs(v)
    return "strong" if a >= 1.0 else "moderate" if a >= 0.3 else "slight"


def reason_codes(
    values: pd.Series, X_row: pd.Series, display_row: pd.Series | None = None, top_k: int = 5
) -> list[dict]:
    """Top reasons pushing ONE transaction's score up (and the strongest pushing it down).

    Inputs that describe the same thing (``TransactionAmt`` and ``amt_log1p``; the hour and its
    sine/cosine) are merged into one reason by summing their SHAP values, which is exact
    because SHAP values are additive. ``values`` and ``X_row`` are one row of
    ``Explanation.values`` / ``Explanation.X``; ``display_row`` (optional) is the matching
    feature-frame row, used to show original category values instead of integer codes.
    """
    desc = pd.Series({f: describe_feature(f) for f in values.index})
    summed = values.groupby(desc).sum()
    rep = values.abs().groupby(desc).idxmax()  # the member that carries most of the push
    order = summed.sort_values(ascending=False)
    up = [d for d in order.index if order[d] > 0][:top_k]
    down = [d for d in order.index[::-1] if order[d] < 0][: max(1, top_k // 2)]
    out = []
    for d in [*up, *down]:
        f = rep[d]
        v = float(summed[d])
        shown = _display_value(f, X_row.get(f), display_row)
        direction = "raised" if v > 0 else "lowered"
        out.append(
            {
                "feature": f,
                "family": family_of(f),
                "description": d,
                "value": shown,
                "shap_log_odds": v,
                "direction": "increases_risk" if v > 0 else "decreases_risk",
                "strength": _strength(v),
                "text": f"{d} = {shown}: {_strength(v)}ly {direction} the risk score.",
            }
        )
    return out


def _pct(p: float) -> str:
    """Never print 100.0 % or 0.0 % for a model estimate."""
    if p > 0.999:
        return "> 99.9%"
    if p < 0.001:
        return "< 0.1%"
    return f"{p:.1%}"


def explain_text(codes: list[dict], probability: float, threshold: float, rest: float | None = None) -> str:
    """A short narrative for an investigator. States what the model used, not what happened."""
    up = [c for c in codes if c["direction"] == "increases_risk"]
    down = [c for c in codes if c["direction"] == "decreases_risk"]
    flagged = probability >= threshold
    lines = [
        f"Model risk estimate: {_pct(probability)} "
        f"({'at or above' if flagged else 'below'} the review threshold of {threshold:.1%}).",
    ]
    if up:
        lines.append("Main factors raising the estimate:")
        lines += [f"  - {c['description']}: {c['value']} ({c['strength']})" for c in up]
    if down:
        lines.append("Main factors lowering the estimate:")
        lines += [f"  - {c['description']}: {c['value']} ({c['strength']})" for c in down]
    if rest is not None and abs(rest) >= 0.3:
        lines.append(
            f"All other inputs together {'raised' if rest > 0 else 'lowered'} the estimate further "
            f"({_strength(rest)}); the listed factors are not the whole picture."
        )
    lines.append(
        "These are the patterns the model weighed for this transaction. They are not proof of fraud "
        "and not causes; confirm with case evidence before acting."
    )
    return "\n".join(lines)
