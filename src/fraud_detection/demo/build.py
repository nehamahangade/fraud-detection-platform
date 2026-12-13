"""Build the self-contained SYNTHETIC demo: data, model, store and reports in a scratch folder.

The hosted demo has no access to the competition data or the project's trained model. This
module generates synthetic raw files (``demo.synthetic``) and runs the project's own pipeline on
them, step by step, inside a separate project root:

    EDA -> model experiment -> explanations -> store load -> batch scoring -> monitoring -> events

Each step is the normal command-line module, run in a subprocess with ``FRAUDLENS_ROOT`` pointing
at the demo folder, so nothing is written to the repository, the real data folders or a real
database. A finished build is reused; a lock stops two sessions from building at once.

    python -m fraud_detection.demo.build [--root PATH]

This module must not import ``fraud_detection.config``: the configuration resolves the project
root when first imported, and the demo sets that root first.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from fraud_detection.demo.synthetic import SEED, write_raw_files

REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD_ID = f"synthetic-v1-seed{SEED}"
DB_URL = "sqlite:///data/processed/fraudlens.db"  # relative: resolved against the demo root

STEPS: list[tuple[str, list[str]]] = [
    ("Profiling the synthetic data", ["fraud_detection.analysis.run_eda"]),
    ("Training and selecting the demo model", ["fraud_detection.models.experiment"]),
    ("Computing SHAP explanations", ["fraud_detection.explainability.run_explain", "--sample", "3000"]),
    (
        "Loading transaction history into the store",
        ["fraud_detection.serving.load_history", "--create-schema"],
    ),
    (
        "Scoring every time window",
        ["fraud_detection.serving.batch"]
        + [a for w in ("train", "validation", "holdout", "test") for a in ("--window", w)],
    ),
    ("Running drift and performance monitoring", ["fraud_detection.monitoring.run_monitoring"]),
    (
        "Replaying unlabelled transactions as events",
        ["fraud_detection.serving.events", "replay", "--limit", "120"],
    ),
]


def default_root() -> Path:
    return (
        Path(os.environ.get("FRAUDLENS_DEMO_ROOT") or Path(tempfile.gettempdir()) / "fraudlens-demo")
        / BUILD_ID
    )


def is_built(root: Path) -> bool:
    return (root / "DEMO_BUILT.json").is_file()


def _env(root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FRAUDLENS_", "POSTGRES_"))}
    src = str(REPO_ROOT / "src")
    env.update(
        FRAUDLENS_ROOT=str(root),
        FRAUDLENS_DATABASE_URL=DB_URL,
        FRAUDLENS_MODE="local",  # the build writes its own synthetic store; the app then opens it read-only
        MPLBACKEND="Agg",
        PYTHONPATH=src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
    )
    return env


def build(root: Path, progress: Callable[[str, int, int], None] | None = None) -> Path:
    """Build the demo under ``root`` unless a finished build is already there. Returns ``root``."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with open(root.parent / f"{root.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # a second session waits here, then finds the build done
        if is_built(root):
            return root
        if root.exists():
            shutil.rmtree(root)  # an interrupted earlier attempt
        (root / "configs").mkdir(parents=True)
        shutil.copy(REPO_ROOT / "configs" / "config.yaml", root / "configs" / "config.yaml")
        total = len(STEPS) + 1
        started = time.time()
        if progress:
            progress("Generating synthetic transactions", 1, total)
        counts = write_raw_files(root / "data" / "raw")
        env = _env(root)
        for i, (label, args) in enumerate(STEPS, start=2):
            if progress:
                progress(label, i, total)
            res = subprocess.run(
                [sys.executable, "-m", *args], cwd=root, env=env, capture_output=True, text=True
            )
            (root / "build_logs").mkdir(exist_ok=True)
            (root / "build_logs" / f"{i:02d}_{args[0].rsplit('.', 1)[-1]}.log").write_text(
                res.stdout + res.stderr
            )
            if res.returncode != 0:
                raise RuntimeError(f"Demo build step failed: {label}")
        (root / "DEMO_BUILT.json").write_text(
            json.dumps(
                {
                    "build": BUILD_ID,
                    "rows": counts,
                    "seconds": round(time.time() - started, 1),
                    "synthetic": True,
                }
            )
        )
    return root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None)
    root = build(ap.parse_args().root or default_root(), lambda s, i, n: print(f"[{i}/{n}] {s}", flush=True))
    print(root)


if __name__ == "__main__":
    main()
