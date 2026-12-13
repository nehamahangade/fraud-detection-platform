"""Saved summaries must not contain machine-specific absolute paths."""

from pathlib import Path

from fraud_detection.config import PROJECT_ROOT, project_relative


def test_absolute_path_inside_root_becomes_relative(tmp_path: Path) -> None:
    target = tmp_path / "models" / "fraudlens-xgboost-1"
    assert project_relative(target, root=tmp_path) == "models/fraudlens-xgboost-1"


def test_default_root_is_the_project_root() -> None:
    assert project_relative(PROJECT_ROOT / "reports" / "model") == "reports/model"


def test_sqlite_uri_keeps_scheme_with_relative_path(tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
    assert project_relative(uri, root=tmp_path) == "sqlite:///mlruns/mlflow.db"


def test_file_uri_keeps_scheme_with_relative_path(tmp_path: Path) -> None:
    uri = (tmp_path / "mlruns" / "artifacts").as_uri()
    assert project_relative(uri, root=tmp_path) == "file://mlruns/artifacts"


def test_path_outside_root_is_still_relative(tmp_path: Path) -> None:
    root = tmp_path / "project"
    out = project_relative(tmp_path / "elsewhere" / "x.db", root=root)
    assert out == "../elsewhere/x.db"
    assert not Path(out).is_absolute()


def test_relative_paths_and_remote_uris_are_unchanged(tmp_path: Path) -> None:
    assert project_relative("models/v1", root=tmp_path) == "models/v1"
    assert project_relative("http://mlflow:5000", root=tmp_path) == "http://mlflow:5000"
    assert project_relative("sqlite:///mlruns/mlflow.db", root=tmp_path) == "sqlite:///mlruns/mlflow.db"


def test_result_contains_no_home_directory(tmp_path: Path) -> None:
    out = project_relative(tmp_path / "a" / "b.json", root=tmp_path)
    assert str(Path.home()) not in out and not out.startswith("/")
