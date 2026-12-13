"""Fitted feature pipeline: learned on the training window only, applied unchanged elsewhere.

``FeatureBuilder.fit`` learns, from training rows only:
  * category vocabularies for string categoricals (rare and unseen values share one code),
  * frequency maps for high-cardinality identifiers,
  * which columns to drop (near-empty, near-constant),
  * which V columns are redundant (|r| >= 0.95, greedy, reproducible sample),
  * which columns form shared missingness blocks (one indicator per block).
``transform`` then produces a float32 matrix with a fixed column order. Validation/holdout/test
rows never influence any of these decisions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from fraud_detection.analysis.quality import missing_pattern_groups, redundant_pairs
from fraud_detection.data import schema
from fraud_detection.features.engineering import NON_MODEL_COLUMNS
from fraud_detection.features.leakage import assert_no_leakage

ENGINEERED_CATEGORICALS = [
    "P_email_provider",
    "R_email_provider",
    "P_email_suffix",
    "R_email_suffix",
    "os_family",
    "browser_family",
    "device_family",
]
FREQUENCY_COLUMNS = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
    "id_30",
    "id_31",
    "id_33",
    "device_family",
]
#: Numeric-valued identifiers: meaningful to tree splits, meaningless as linear magnitudes.
ID_LIKE_NUMERIC = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "id_13",
    "id_14",
    "id_17",
    "id_18",
    "id_19",
    "id_20",
    "id_21",
    "id_22",
    "id_24",
    "id_25",
    "id_26",
    "id_32",
]
RARE_CODE = -1.0
FORBIDDEN = frozenset(schema.NON_FEATURE_COLS) | NON_MODEL_COLUMNS | {"window"}


class FeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        min_category_count: int = 20,
        constant_share: float = 0.999,
        missing_share: float = 0.999,
        v_corr_threshold: float = 0.95,
        corr_sample_rows: int = 200_000,
        random_state: int = 42,
    ):
        self.min_category_count = min_category_count
        self.constant_share = constant_share
        self.missing_share = missing_share
        self.v_corr_threshold = v_corr_threshold
        self.corr_sample_rows = corr_sample_rows
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y=None) -> FeatureBuilder:
        self.n_fit_rows_ = len(X)
        cat_inputs = [c for c in [*schema.CATEGORICAL_COLS, *ENGINEERED_CATEGORICALS] if c in X.columns]
        self.code_columns_ = [c for c in cat_inputs if not pd.api.types.is_numeric_dtype(X[c])]
        self.vocab_ = {}
        for c in self.code_columns_:
            vc = X[c].dropna().astype(str).value_counts()
            kept = vc[vc >= self.min_category_count].index
            self.vocab_[c] = {v: float(i) for i, v in enumerate(sorted(kept))}
        self.freq_maps_ = {
            c: X[c].astype(str).where(X[c].notna()).value_counts(normalize=True).to_dict()
            for c in FREQUENCY_COLUMNS
            if c in X.columns
        }

        numeric = [
            c
            for c in X.columns
            if c not in FORBIDDEN and c not in self.code_columns_ and pd.api.types.is_numeric_dtype(X[c])
        ]
        self.dropped_ = {}
        keep = []
        for c in numeric:
            s = X[c]
            miss = s.isna().mean()
            top = s.value_counts(normalize=True, dropna=True)
            if miss >= self.missing_share:
                self.dropped_[c] = f"missing share {miss:.4f} >= {self.missing_share}"
            elif len(top) == 0 or top.iloc[0] >= self.constant_share:
                self.dropped_[c] = (
                    f"top value share {top.iloc[0] if len(top) else 1:.4f} >= {self.constant_share}"
                )
            else:
                keep.append(c)

        v_kept = [c for c in schema.V_COLS if c in keep]
        pairs = redundant_pairs(
            X, v_kept, threshold=self.v_corr_threshold, max_rows=self.corr_sample_rows, seed=self.random_state
        )
        partners: dict[str, set[str]] = {}
        for a, b in zip(pairs["a"], pairs["b"], strict=True):
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
        removed: set[str] = set()
        for c in v_kept:  # greedy in column order: keep c, drop everything highly correlated with it
            if c in removed:
                continue
            for p in partners.get(c, ()):
                if p not in removed and p != c:
                    removed.add(p)
                    self.dropped_[p] = f"|r| >= {self.v_corr_threshold} with {c} (training sample)"
        keep = [c for c in keep if c not in removed]
        self.numeric_columns_ = keep

        block_cols = [
            c
            for c in [*schema.V_COLS, *schema.D_COLS, *schema.M_COLS, *schema.IDENTITY_ID_COLS]
            if c in X.columns
        ]
        groups = missing_pattern_groups(X, block_cols)
        groups = groups[
            (groups["n_columns"] >= 2) & (groups["pct_missing"] > 0.1) & (groups["pct_missing"] < 99.9)
        ]
        self.block_indicators_ = {f"miss_block_{i:02d}": cols[0] for i, cols in enumerate(groups["columns"])}
        self.block_members_ = {f"miss_block_{i:02d}": list(cols) for i, cols in enumerate(groups["columns"])}

        self.feature_names_ = [
            *self.numeric_columns_,
            *self.code_columns_,
            *(f"freq_{c}" for c in self.freq_maps_),
            *self.block_indicators_,
        ]
        assert_no_leakage(self.feature_names_, extra_forbidden=FORBIDDEN)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols: dict[str, np.ndarray] = {}
        for c in self.numeric_columns_:
            cols[c] = X[c].to_numpy(dtype=np.float32, na_value=np.nan)
        for c in self.code_columns_:
            s = X[c]
            mapped = s.astype(str).map(self.vocab_[c]).astype("float64")
            mapped = mapped.where(s.isna() | mapped.notna(), RARE_CODE)  # rare or unseen
            cols[c] = mapped.where(s.notna()).to_numpy(dtype=np.float32)
        for c, fmap in self.freq_maps_.items():
            s = X[c]
            f = s.astype(str).map(fmap).astype("float64").fillna(0.0)  # unseen in training -> 0
            cols[f"freq_{c}"] = f.where(s.notna()).to_numpy(dtype=np.float32)
        for name, rep in self.block_indicators_.items():
            cols[name] = X[rep].isna().to_numpy(dtype=np.float32)
        return pd.DataFrame(cols, index=X.index)[self.feature_names_]

    # --------------------------------------------------------------- helpers
    @property
    def linear_numeric_columns_(self) -> list[str]:
        """Columns a linear model treats as magnitudes (identifiers and category codes excluded)."""
        return [c for c in self.feature_names_ if c not in self.code_columns_ and c not in ID_LIKE_NUMERIC]

    def describe(self) -> dict:
        return {
            "n_fit_rows": self.n_fit_rows_,
            "n_features": len(self.feature_names_),
            "n_numeric": len(self.numeric_columns_),
            "n_categorical_codes": len(self.code_columns_),
            "n_frequency": len(self.freq_maps_),
            "n_missing_block_indicators": len(self.block_indicators_),
            "n_dropped": len(self.dropped_),
            "dropped_by_reason": pd.Series(self.dropped_).str.split(" ").str[0].value_counts().to_dict(),
        }
