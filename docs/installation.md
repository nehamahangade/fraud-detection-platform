# Installation

## Prerequisites

| Requirement | Needed for | Notes |
|---|---|---|
| Python 3.11+ | Everything | Tested with 3.11.7 |
| IEEE-CIS data | Any real analysis | See [dataset.md](dataset.md) |
| Docker + Docker Compose | Containerised stack (Postgres, MLflow, API, console) | Optional for local development |
| PostgreSQL 16 | Persisting scores and cases (Phase 5) | Provided by Docker Compose; or install locally |
| libomp (macOS) | XGBoost | `brew install libomp` if `import xgboost` fails |

## Local (virtualenv)

```bash
cd FraudLens
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .          # makes `fraud_detection` importable everywhere
cp .env.example .env      # then set POSTGRES_PASSWORD etc.
```

Verify:

```bash
pytest                                       # unit tests; real-data tests skip until data exists
ruff check .
python -m fraud_detection.data.acquisition   # data readiness
```

## Docker

> Not yet run: see [Verifying the Docker / PostgreSQL path](#verifying-the-docker--postgresql-path).

```bash
cp .env.example .env      # POSTGRES_PASSWORD must be set; compose refuses to start otherwise
docker compose up --build
```

| Service | URL |
|---|---|
| API | http://localhost:8000/docs |
| Console | http://localhost:8501 |
| MLflow | http://localhost:5000 |
| Postgres | localhost:5432 (schema from `database/schema.sql` on first start) |

`data/` and `models/` are mounted read-only into the API and console containers; the console
also mounts `reports/` (it can re-run the monitoring report) and `docs/` (read-only).

The containers start with an empty PostgreSQL store. Load and score it from the host, where the
virtualenv and the data already are, using the published port:

```bash
export POSTGRES_HOST=localhost            # POSTGRES_PASSWORD etc. come from .env
python -m fraud_detection.serving.load_history
for w in train validation holdout test; do python -m fraud_detection.serving.batch --window $w; done
python -m fraud_detection.monitoring.run_monitoring
```

## Verifying the Docker / PostgreSQL path

Docker and PostgreSQL were **not available on the machine this project was built on**, so the
steps below have not been run. Everything else was verified on SQLite through the same SQLAlchemy
code. To verify:

1. `docker compose up -d postgres` and wait for `healthy` (`docker compose ps`).
2. `docker compose exec postgres psql -U fraudlens -d fraudlens -c '\dt fraudlens.*'`: expect
   `transactions`, `model_versions`, `predictions`, `investigation_cases`, `case_events`,
   `scoring_runs`, `event_log`.
3. Run the load and batch commands above. Expect the holdout check to pass (the batch job
   compares PR-AUC with the value stored in the model's metadata), and
   `SELECT split, count(*) FROM fraudlens.transactions GROUP BY 1` to match the row counts of
   the same windows loaded into SQLite.
4. `docker compose up --build api dashboard`; `curl localhost:8000/status` should report the
   database `connected` after the first `/model` call.
5. In the console (http://localhost:8501), record a case action in the Workbench and check
   `SELECT * FROM fraudlens.case_events`.
6. Re-score a stored transaction from the Explorer: the note under the score should read
   "identical".

What is most likely to need attention: the `ON CONFLICT` upserts in `serving/store.py`, the
`search_path` (tables live in schema `fraudlens`), and file ownership of the writable
`reports/` mount for the container user.
