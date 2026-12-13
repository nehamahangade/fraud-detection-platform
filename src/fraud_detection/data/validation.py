"""Data quality validation and missing-value analysis.

Validation never silently fixes data. It returns a report of issues with severities;
``ValidationReport.raise_for_errors()`` stops the pipeline on any error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from fraud_detection.data import schema

Severity = Literal["error", "warning"]


@dataclass
class Issue:
    check: str
    severity: Severity
    message: str


@dataclass
class ValidationReport:
    dataset: str
    n_rows: int
    n_cols: int
    issues: list[Issue] = field(default_factory=list)

    def add(self, check: str, severity: Severity, message: str) -> None:
        self.issues.append(Issue(check, severity, message))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if self.errors:
            detail = "; ".join(f"[{i.check}] {i.message}" for i in self.errors)
            raise DataValidationError(f"{self.dataset} failed validation: {detail}")


class DataValidationError(ValueError):
    pass


def validate_transactions(
    df: pd.DataFrame, dataset: str, labelled: bool, required_cols: list[str] | None = None
) -> ValidationReport:
    """Check a (merged or raw) transaction frame against the dataset contract."""
    report = ValidationReport(dataset, len(df), df.shape[1])

    if df.empty:
        report.add("non_empty", "error", "frame has no rows")
        return report

    required = required_cols or [schema.ID_COL, schema.TIME_COL, schema.AMOUNT_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        report.add("required_columns", "error", f"missing required columns: {missing}")
        return report

    ids = df[schema.ID_COL]
    if ids.isna().any():
        report.add("id_not_null", "error", f"{int(ids.isna().sum())} null TransactionID values")
    if ids.duplicated().any():
        report.add("id_unique", "error", f"{int(ids.duplicated().sum())} duplicate TransactionIDs")

    dt = df[schema.TIME_COL]
    if dt.isna().any():
        report.add("time_not_null", "error", f"{int(dt.isna().sum())} null TransactionDT values")
    if (dt < 0).any():
        report.add("time_non_negative", "error", f"{int((dt < 0).sum())} negative TransactionDT")

    amt = df[schema.AMOUNT_COL]
    if amt.isna().any():
        report.add("amount_not_null", "error", f"{int(amt.isna().sum())} null TransactionAmt")
    if (amt <= 0).any():
        report.add(
            "amount_positive", "warning", f"{int((amt <= 0).sum())} non-positive TransactionAmt values"
        )

    has_target = schema.TARGET_COL in df.columns
    if labelled:
        if not has_target:
            report.add("target_present", "error", "labelled split has no isFraud column")
        else:
            y = df[schema.TARGET_COL]
            bad = ~y.isin([0, 1])
            if bad.any():
                report.add(
                    "target_binary",
                    "error",
                    f"{int(bad.sum())} isFraud values outside {{0, 1}} (incl. nulls)",
                )
            elif y.nunique() < 2:
                report.add("target_both_classes", "warning", "isFraud contains a single class")
    elif has_target:
        report.add("target_absent", "error", "unlabelled split contains isFraud — possible label leakage")

    fully_null = [c for c in df.columns if df[c].isna().all()]
    if fully_null:
        report.add(
            "fully_null_columns", "warning", f"{len(fully_null)} columns are entirely null: {fully_null[:10]}"
        )
    return report


def check_temporal_order(train: pd.DataFrame, test: pd.DataFrame) -> ValidationReport:
    """The competition test period follows the training period; overlap would break the
    assumption behind time-aware validation."""
    report = ValidationReport("train_vs_test", len(train) + len(test), train.shape[1])
    train_max, test_min = train[schema.TIME_COL].max(), test[schema.TIME_COL].min()
    if test_min <= train_max:
        report.add(
            "temporal_order", "error", f"test starts (DT={test_min}) before training ends (DT={train_max})"
        )
    overlap = set(train[schema.ID_COL]) & set(test[schema.ID_COL])
    if overlap:
        report.add("id_disjoint", "error", f"{len(overlap)} TransactionIDs appear in both splits")
    return report


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missingness with feature family, sorted by share missing (descending)."""
    n = len(df)
    n_missing = df.isna().sum()
    out = pd.DataFrame(
        {
            "column": df.columns,
            "feature_group": [schema.feature_group(c) for c in df.columns],
            "dtype": df.dtypes.astype(str).values,
            "n_missing": n_missing.values,
            "pct_missing": (n_missing.values / n * 100) if n else 0.0,
        }
    )
    return out.sort_values(["pct_missing", "column"], ascending=[False, True]).reset_index(drop=True)


def missing_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Mean missingness per feature family — the V/D/id blocks have very different patterns."""
    s = missing_value_summary(df)
    return (
        s.groupby("feature_group")
        .agg(
            n_columns=("column", "size"),
            mean_pct_missing=("pct_missing", "mean"),
            max_pct_missing=("pct_missing", "max"),
        )
        .sort_values("mean_pct_missing", ascending=False)
        .reset_index()
    )
