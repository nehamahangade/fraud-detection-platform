"""Load a persisted model version from models/<version>/ (written by models.experiment).

One loader is shared by explainability and serving so both use exactly the artifacts that
were evaluated: fitted FeatureBuilder -> model pipeline -> calibrator -> threshold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection.config import get_settings
from fraud_detection.features.engineering import build_feature_frame
from fraud_detection.features.pipeline import FeatureBuilder
from fraud_detection.models.zoo import ModelConfig, predict_score

REQUIRED_FILES = (
    "feature_builder.joblib",
    "model_pipeline.joblib",
    "calibrator.joblib",
    "threshold.json",
    "metadata.json",
    "feature_definitions.json",
)


class ModelNotAvailableError(FileNotFoundError):
    """No complete model version is present."""


def list_versions(models_dir: Path | None = None) -> list[Path]:
    """Complete model versions, oldest first (version names embed a UTC timestamp)."""
    d = models_dir or get_settings().models_dir
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob("fraudlens-*") if all((p / f).is_file() for f in REQUIRED_FILES))


@dataclass
class ModelBundle:
    path: Path
    builder: FeatureBuilder
    pipeline: object
    calibrator: object
    threshold: float
    metadata: dict
    definitions: list[dict]
    config: ModelConfig = field(init=False)

    def __post_init__(self):
        m = self.metadata["model"]
        self.config = ModelConfig(m["family"], m["strategy"], m["params"], label="persisted")

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    @property
    def feature_names(self) -> list[str]:
        return list(self.builder.feature_names_)

    # ----------------------------------------------------------------- scoring
    def transform(self, feature_frame: pd.DataFrame) -> pd.DataFrame:
        """Feature-frame rows (output of build_feature_frame) -> model input matrix."""
        return self.builder.transform(feature_frame)

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return predict_score(self.pipeline, self.config, X)

    def probability(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated fraud probability for model-input rows."""
        return self.calibrator.transform(self.raw_score(X))

    def score_raw_transactions(self, raw: pd.DataFrame) -> np.ndarray:
        """Raw merged transactions (WITH their prior history rows) -> calibrated probability."""
        return self.probability(self.transform(build_feature_frame(raw)))


def load_bundle(version: str | None = None, models_dir: Path | None = None) -> ModelBundle:
    versions = list_versions(models_dir)
    if not versions:
        raise ModelNotAvailableError(
            f"No complete model version in {models_dir or get_settings().models_dir}. "
            "Run `python -m fraud_detection.models.experiment` first."
        )
    if version is None:
        path = versions[-1]
    else:
        matches = [p for p in versions if p.name == version]
        if not matches:
            raise ModelNotAvailableError(f"model version {version!r} not found")
        path = matches[0]
    thr = json.loads((path / "threshold.json").read_text())
    return ModelBundle(
        path=path,
        builder=joblib.load(path / "feature_builder.joblib"),
        pipeline=joblib.load(path / "model_pipeline.joblib"),
        calibrator=joblib.load(path / "calibrator.joblib"),
        threshold=float(thr["threshold"]),
        metadata=json.loads((path / "metadata.json").read_text()),
        definitions=json.loads((path / "feature_definitions.json").read_text()),
    )
