"""Request and response models for the scoring API.

A request carries one transaction in the IEEE-CIS column vocabulary. The common fields are
typed explicitly; the masked families (C, D, M, V, id_) go in ``fields`` and are validated
against the data contract, so a misspelt column is rejected instead of silently ignored.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fraud_detection.data import schema

_TYPED = {
    schema.ID_COL,
    schema.TIME_COL,
    schema.AMOUNT_COL,
    "ProductCD",
    *schema.CARD_COLS,
    *schema.ADDR_COLS,
    *schema.DIST_COLS,
    *schema.EMAIL_COLS,
    "DeviceType",
    "DeviceInfo",
}
#: Columns accepted in ``fields``: every other contract column except the label.
EXTRA_COLUMNS = frozenset(
    c
    for c in [*schema.TRANSACTION_FEATURE_COLS, *schema.IDENTITY_ID_COLS]
    if c not in _TYPED and c != schema.TARGET_COL
)
_STRING_EXTRA = frozenset(c for c in EXTRA_COLUMNS if c in schema.CATEGORICAL_COLS)
_IDENTITY_FIELDS = frozenset(schema.IDENTITY_ID_COLS) | {"DeviceType", "DeviceInfo"}

RiskBand = Literal["low", "elevated", "high", "critical"]


class TransactionIn(BaseModel):
    """One card-not-present transaction, as it would arrive for scoring."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    TransactionID: int = Field(gt=0)
    TransactionDT: int = Field(ge=0, description="Seconds from the dataset's reference point.")
    TransactionAmt: float = Field(gt=0, lt=1_000_000)
    ProductCD: Literal["W", "C", "H", "R", "S"]
    card1: int | None = Field(default=None, ge=0)
    card2: float | None = None
    card3: float | None = None
    card4: str | None = Field(default=None, max_length=40)
    card5: float | None = None
    card6: str | None = Field(default=None, max_length=40)
    addr1: float | None = None
    addr2: float | None = None
    dist1: float | None = None
    dist2: float | None = None
    P_emaildomain: str | None = Field(default=None, max_length=100)
    R_emaildomain: str | None = Field(default=None, max_length=100)
    DeviceType: Literal["desktop", "mobile"] | None = None
    DeviceInfo: str | None = Field(default=None, max_length=200)
    fields: dict[str, float | str | None] = Field(
        default_factory=dict,
        description="Other contract columns: C1–C14, D1–D15, M1–M9, V1–V339, id_01–id_38.",
    )

    @field_validator("fields")
    @classmethod
    def _known_columns(cls, v: dict) -> dict:
        unknown = sorted(set(v) - EXTRA_COLUMNS)
        if unknown:
            raise ValueError(f"unknown column(s) in fields: {unknown[:10]}")
        for k, val in v.items():
            if val is None:
                continue
            if isinstance(val, str):
                # declared-categorical columns may be strings or numeric codes (e.g. id_13);
                # whether a value fits the model's column type is checked by the scorer
                if k not in _STRING_EXTRA:
                    raise ValueError(f"{k} must be numeric")
                if len(val) > 200:
                    raise ValueError(f"{k} must be at most 200 characters")
        for m in (c for c in v if c.startswith("M") and c[1:].isdigit() and v[c] is not None):
            if m != "M4" and v[m] not in ("T", "F"):
                raise ValueError(f"{m} must be 'T' or 'F'")
        return v

    @model_validator(mode="after")
    def _finite(self):
        import math

        for k, val in [*self.__dict__.items(), *self.fields.items()]:
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"{k} must be finite")
        return self

    def to_row(self) -> dict:
        """Flat dict in contract column names, with ``has_identity`` derived like the training join."""
        row = {k: v for k, v in self.model_dump(exclude={"fields"}).items()}
        row.update(self.fields)
        row["has_identity"] = int(any(row.get(c) is not None for c in _IDENTITY_FIELDS))
        return row


def payload_from_raw(row: dict) -> dict:
    """A merged-frame row (contract column names) -> request body for :class:`TransactionIn`.

    Missing values become None (typed fields) or are omitted (``fields``). The label and the
    derived ``has_identity`` flag are never sent: the service derives the flag itself.
    """
    import numpy as np
    import pandas as pd

    typed = set(TransactionIn.model_fields) - {"fields"}

    def clean(v):
        if v is None or (np.ndim(v) == 0 and pd.isna(v)):
            return None
        return v.item() if isinstance(v, np.generic) else v

    body: dict = {}
    fields: dict = {}
    for c, v in row.items():
        if c in (schema.TARGET_COL, "has_identity"):
            continue
        v = clean(v)
        if c in typed:
            body[c] = v
        elif v is not None:
            fields[c] = v
    body["fields"] = fields
    return body


class ReasonCode(BaseModel):
    feature: str
    family: str
    description: str
    value: str
    shap_log_odds: float
    direction: Literal["increases_risk", "decreases_risk"]
    strength: Literal["strong", "moderate", "slight"]
    text: str


class ScoreResponse(BaseModel):
    transaction_id: int
    model_version: str
    fraud_probability: float = Field(ge=0, le=1, description="Calibrated probability from the trained model.")
    risk_band: RiskBand
    is_flagged: bool
    threshold: float
    reasons: list[ReasonCode]
    other_inputs_log_odds: float = Field(
        description="Combined push of every input not listed in reasons (log-odds). "
        "The reasons are not the whole story."
    )
    base_log_odds: float = Field(
        description="The model's average output (SHAP expected value); reasons start from here."
    )
    model_log_odds: float = Field(
        description="Base + every input's push: the model's raw output, before calibration to a probability."
    )
    history_rows_used: int = Field(description="Earlier transactions on the same card read from the store.")
    persisted: bool
    scored_at: datetime
    notice: str = (
        "Model output for review prioritisation. Not a decision and not proof of fraud. Reasons are model "
        "attributions, not causes."
    )


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[TransactionIn] = Field(min_length=1, max_length=500)


class BatchResponse(BaseModel):
    results: list[ScoreResponse]


class ComponentStatus(BaseModel):
    state: str
    detail: str


class StatusResponse(BaseModel):
    service: str
    version: str
    mode: str = Field(
        "local", description="local: full workflow; demo: read-only, nothing is stored (persist is ignored)."
    )
    data: ComponentStatus
    model: ComponentStatus
    database: ComponentStatus


class ModelInfo(BaseModel):
    model_version: str
    family: str
    strategy: str
    n_features: int
    calibration: str
    threshold: float
    threshold_policy: str
    risk_bands: dict[str, str]
    training_window: dict
    holdout_metrics: dict
    intended_use: str
