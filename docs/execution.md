# Execution

Commands assume the virtualenv is active and you are in the project root.

## Phases 1–5

| Task | Command |
|---|---|
| Check data readiness | `python -m fraud_detection.data.acquisition` (exit 0 = ready, 1 = setup required) |
| Run tests | `pytest` · with coverage: `pytest --cov=fraud_detection` |
| Real-data tests only | `pytest -m requires_data` |
| Lint | `ruff check .` |
| API | `uvicorn api.main:app --reload` → `GET /health`, `GET /status` |
| Full stack | `docker compose up --build` |
| Phase 2 EDA | `python -m fraud_detection.analysis.run_eda` (~2 min; add `--refresh-cache` to rebuild `data/interim/*.parquet` from raw) |
| Phase 3 experiment | `python -m fraud_detection.models.experiment` (~1 h on a 10-core laptop, ~10 GB RAM). Needs the Phase 2 cache `data/interim/train_merged.parquet`, or reads raw. Writes `reports/model/`, `reports/figures/model_*.png`, `reports/model_report.md`, `reports/feature_catalog.md`, `data/processed/split_manifest.parquet` and `models/<version>/` |
| Phase 3 smoke test | `python -m fraud_detection.models.experiment --quick` (~4 min on a 1/8 row sample; writes only `reports/model_quick/`; **its numbers are not results**) |
| Browse runs | `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` |
| Model report only | `python -m fraud_detection.models.report` (re-renders `reports/model_report.md` from saved results) |
| Phase 4 explanations | `python -m fraud_detection.explainability.run_explain` (~5 min). Writes `reports/explainability/`, `reports/figures/shap_*.png`, `reports/explainability_report.md` |
| Seed the transaction store | `FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db python -m fraud_detection.serving.load_history --create-schema` (or PostgreSQL via `POSTGRES_*`) |
| Scoring API | `uvicorn api.main:app` → `/docs`; see [api.md](api.md) |

## Phases 6–8: scoring, monitoring, events, console

| Task | Command |
|---|---|
| Point at the store | `export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db` (relative paths resolve against the project root) |
| Batch-score a window | `python -m fraud_detection.serving.batch --window {train,validation,holdout,test}` (~60 s for all four, ~5.7 GB peak). Writes `data/processed/scored/<window>.parquet` and the store; holdout refuses to write unless its PR-AUC equals the stored value. `--no-db` skips the store. |
| Monitoring report | `python -m fraud_detection.monitoring.run_monitoring` (~20 s) → `reports/monitoring/` |
| Replay events | `python -m fraud_detection.serving.events replay --limit 300 [--from-day N]` |
| Process an events file | `python -m fraud_detection.serving.events consume --file events.jsonl` |
| Console | `streamlit run dashboard/app.py` (start the API first to have explanations served by it) |
| Dashboard tests | `pytest tests/integration/test_dashboard.py` (needs the scored store; works on a copy) |

Order on a fresh checkout with data and a trained model: `load_history --create-schema` →
batch (train, validation, holdout, test) → `run_monitoring` → API → console.
