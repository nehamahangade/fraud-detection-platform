"""Model definitions and imbalance strategies.

Every candidate is an ``imblearn.pipeline.Pipeline``. Samplers inside it run only during
``fit`` (on the rows passed to fit = the training window), never at predict time, so no
resampling can touch validation, holdout or test rows.

Strategy applicability (decided before seeing results):
* ``none`` / ``class_weight`` / ``undersample``: all supervised models.
* ``smote``: logistic regression only. SMOTE interpolates between neighbours, which needs a
  complete numeric space. The linear representation (median-imputed, scaled, one-hot) is one;
  the tree representation keeps native NaN and arbitrary category codes, where interpolated
  points would be meaningless (a code of 3.4 between categories 3 and 4 does not exist).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from fraud_detection.features.pipeline import FeatureBuilder

#: minority / majority ratio after resampling (1 fraud : 5 legitimate)
RESAMPLE_RATIO = 0.2
STRATEGIES = {
    "logreg": ("none", "class_weight", "undersample", "smote"),
    "random_forest": ("none", "class_weight", "undersample"),
    "xgboost": ("none", "class_weight", "undersample"),
    "isolation_forest": ("none",),
}


@dataclass
class ModelConfig:
    family: str
    strategy: str = "none"
    params: dict = field(default_factory=dict)
    label: str = ""

    def __post_init__(self):
        if self.strategy not in STRATEGIES[self.family]:
            raise ValueError(f"strategy {self.strategy!r} not applicable to {self.family}")
        if not self.label:
            extra = "_".join(f"{k}{v}" for k, v in sorted(self.params.items()))
            self.label = f"{self.family}__{self.strategy}" + (f"__{extra}" if extra else "")

    @property
    def supervised(self) -> bool:
        return self.family != "isolation_forest"


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def linear_preprocessor(builder: FeatureBuilder) -> ColumnTransformer:
    numeric = SkPipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = SkPipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=-2.0)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=200,
                    max_categories=12,
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, builder.linear_numeric_columns_), ("cat", categorical, builder.code_columns_)],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _sampler(strategy: str, seed: int):
    if strategy == "undersample":
        return RandomUnderSampler(sampling_strategy=RESAMPLE_RATIO, random_state=seed)
    if strategy == "smote":
        return SMOTE(sampling_strategy=RESAMPLE_RATIO, k_neighbors=5, random_state=seed)
    return None


def build_pipeline(
    cfg: ModelConfig, builder: FeatureBuilder, y_train: np.ndarray, seed: int = 42
) -> Pipeline:
    pos = int(np.sum(y_train))
    neg = int(len(y_train) - pos)
    steps = []
    sampler = _sampler(cfg.strategy, seed)
    p = dict(cfg.params)
    if cfg.family == "logreg":
        steps.append(("prep", linear_preprocessor(builder)))
        if sampler is not None:
            steps.append(("sampler", sampler))
        clf = LogisticRegression(
            C=p.pop("C", 0.1),
            max_iter=p.pop("max_iter", 400),
            solver="lbfgs",
            class_weight="balanced" if cfg.strategy == "class_weight" else None,
            random_state=seed,
            **p,
        )
    elif cfg.family == "random_forest":
        if sampler is not None:
            steps.append(("sampler", sampler))
        defaults = {"n_estimators": 300, "min_samples_leaf": 20, "max_features": "sqrt", "max_samples": 0.5}
        clf = RandomForestClassifier(
            **{**defaults, **p},
            n_jobs=-1,
            random_state=seed,
            class_weight="balanced_subsample" if cfg.strategy == "class_weight" else None,
        )
    elif cfg.family == "xgboost":
        if sampler is not None:
            steps.append(("sampler", sampler))
        # early_stopping_rounds=None means "train exactly n_estimators" (used for refits without
        # a validation window, e.g. the train+validation staleness experiment).
        es = p.pop("early_stopping_rounds", 150)
        defaults = {
            "n_estimators": 3000,
            "learning_rate": 0.05,
            "max_depth": 8,
            "min_child_weight": 1,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "reg_lambda": 1.0,
        }
        clf = XGBClassifier(
            **{**defaults, **p},
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=es,
            n_jobs=-1,
            random_state=seed,
            scale_pos_weight=(neg / pos) if cfg.strategy == "class_weight" else 1.0,
        )
    elif cfg.family == "isolation_forest":
        steps.append(("impute", SimpleImputer(strategy="median")))
        defaults = {"n_estimators": 300, "max_samples": 512}
        clf = IsolationForest(**{**defaults, **p}, contamination="auto", n_jobs=-1, random_state=seed)
    else:
        raise ValueError(cfg.family)
    steps.append(("clf", clf))
    return Pipeline(steps)


def fit_pipeline(
    pipe: Pipeline,
    cfg: ModelConfig,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame | None = None,
    y_val: np.ndarray | None = None,
) -> dict:
    """Fit; XGBoost early-stops on the validation window (model selection data, not holdout)."""
    t0 = time.perf_counter()
    if cfg.family == "xgboost" and X_val is not None and pipe.named_steps["clf"].early_stopping_rounds:
        pipe.fit(X_train, y_train, clf__eval_set=[(X_val, y_val)], clf__verbose=False)
    elif cfg.family == "isolation_forest":
        pipe.fit(X_train)  # unsupervised: labels are never passed
    else:
        pipe.fit(X_train, y_train)
    info = {"fit_seconds": time.perf_counter() - t0}
    if cfg.family == "xgboost":
        clf = pipe.named_steps["clf"]
        info["best_iteration"] = int(getattr(clf, "best_iteration", clf.n_estimators - 1))
    return info


def predict_score(pipe: Pipeline, cfg: ModelConfig, X: pd.DataFrame) -> np.ndarray:
    """Probability of fraud (supervised) or an anomaly score (higher = more anomalous)."""
    if cfg.supervised:
        return pipe.predict_proba(X)[:, 1]
    return -pipe.score_samples(X)
