"""Project configuration: YAML defaults (configs/config.yaml) plus environment overrides.

Everything that reads or writes files resolves paths through :class:`Settings`, so the
pipeline, API, dashboard and tests agree on where data and models live.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest ancestor containing pyproject.toml (or FRAUDLENS_ROOT if set)."""
    env_root = os.environ.get("FRAUDLENS_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = (start or Path(__file__)).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate the project root (no pyproject.toml above {here}). Set FRAUDLENS_ROOT explicitly."
    )


PROJECT_ROOT = find_project_root()


def project_relative(value: str | os.PathLike, root: Path | None = None) -> str:
    """A path, or a ``sqlite:///`` / ``file://`` URI, written relative to the project root.

    Saved summaries use this so they hold no machine-specific locations: an absolute path
    becomes POSIX-style relative to ``root`` (default: the project root), and an absolute
    SQLite or file URI keeps its scheme with a relative path. Relative paths and other URIs
    (for example an ``http://`` tracking server) are returned unchanged.
    """
    root = Path(root or PROJECT_ROOT).resolve()

    def rel(path: str) -> str:
        p = Path(path)
        if not p.is_absolute():
            return p.as_posix()
        return Path(os.path.relpath(p.resolve(), root)).as_posix()

    text = os.fspath(value)
    for scheme in ("sqlite:///", "file://"):
        if text.startswith(scheme):
            return scheme + rel(text[len(scheme) :])
    if "://" in text:
        return text
    return rel(text)


# --------------------------------------------------------------------------- YAML model


class DataConfig(BaseModel):
    raw_files: dict[str, str]
    id_column: str
    target_column: str
    time_column: str
    assumed_reference_date: str


class ValidationConfig(BaseModel):
    strategy: str
    train_fraction: float = Field(gt=0, lt=1)
    validation_fraction: float = Field(gt=0, lt=1)
    holdout_fraction: float = Field(gt=0, lt=1)
    gap_days: float = Field(ge=0)

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> ValidationConfig:
        total = self.train_fraction + self.validation_fraction + self.holdout_fraction
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Temporal split fractions must sum to 1.0, got {total:.6f}")
        if self.strategy != "temporal":
            raise ValueError(
                f"Only 'temporal' validation is supported (got {self.strategy!r}); "
                "random splits leak future information in transaction data."
            )
        return self


class EvaluationConfig(BaseModel):
    primary_metric: str
    cost_assumptions: dict[str, Any]


class ProjectConfig(BaseModel):
    project: dict[str, Any]
    data: DataConfig
    validation: ValidationConfig
    evaluation: EvaluationConfig
    selection: dict[str, Any] = Field(default_factory=dict)

    @property
    def random_seed(self) -> int:
        return int(self.project.get("random_seed", 42))


def load_project_config(path: Path | None = None) -> ProjectConfig:
    path = path or PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ProjectConfig.model_validate(raw)


# ----------------------------------------------------------------------- environment


class Settings(BaseSettings):
    """Runtime settings from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    fraudlens_env: str = "local"
    # Operating mode. "local" (default): full investigation workflow. "demo": public read-only
    # demonstration; every write to the shared store is refused in the backend (see require_writable).
    # Any other value is a configuration error, so a typo can never silently leave writes enabled.
    fraudlens_mode: Literal["local", "demo"] = "local"
    fraudlens_log_level: str = "INFO"
    fraudlens_log_json: bool = False

    fraudlens_data_dir: Path = Path("data")
    fraudlens_models_dir: Path = Path("models")
    fraudlens_reports_dir: Path = Path("reports")

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "fraudlens"
    postgres_user: str = "fraudlens"
    postgres_password: str = ""

    # Optional full SQLAlchemy URL; overrides the POSTGRES_* parts (e.g. sqlite:///data/processed/fraudlens.db
    # for a local store without Postgres). Never logged.
    fraudlens_database_url: str = ""

    mlflow_tracking_uri: str = "file:./mlruns"
    fraudlens_api_url: str = "http://localhost:8000"

    @property
    def read_only(self) -> bool:
        return self.fraudlens_mode == "demo"

    def _resolve(self, p: Path) -> Path:
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def data_dir(self) -> Path:
        return self._resolve(self.fraudlens_data_dir)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return self._resolve(self.fraudlens_models_dir)

    @property
    def reports_dir(self) -> Path:
        return self._resolve(self.fraudlens_reports_dir)

    @property
    def database_url(self) -> str:
        url = self.fraudlens_database_url
        if url:
            # a relative SQLite path is taken from the project root, not the current directory,
            # so the API, the console and the CLIs open the same file wherever they start
            prefix = "sqlite:///"
            if url.startswith(prefix) and not url.startswith(prefix + "/") and url != prefix + ":memory:":
                return prefix + str(PROJECT_ROOT / url[len(prefix) :])
            return url
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class ReadOnlyModeError(PermissionError):
    """A write was attempted while FraudLens runs as a read-only public demonstration."""


def require_writable(action: str) -> None:
    """Refuse ``action`` in demo mode. Called by every code path that changes shared data."""
    if get_settings().read_only:
        raise ReadOnlyModeError(f"{action} is disabled: FraudLens is running as a read-only demonstration.")


@lru_cache(maxsize=1)
def get_config() -> ProjectConfig:
    return load_project_config()
