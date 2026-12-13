# Getting started

How to set up FraudLens locally and run it end to end. Every command below exists in this
repository. Steps marked **needs data** require the Kaggle files, and steps marked **needs a
model** require a trained model from step 5. Without them, the code reports what is missing
instead of failing silently.

The local path (Python virtual environment and SQLite) is the one the project was built and
tested on. Docker and PostgreSQL are described in [installation.md](installation.md) but have
**not been run**.

## 1. Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11 or later | `pyproject.toml` requires `>=3.11`; developed on 3.11 |
| About 16 GB RAM | Training peaks around 10 GB; batch scoring of the test file around 6 GB |
| A Kaggle account | To accept the competition rules and download the data |
| libomp (macOS only) | `brew install libomp` if `import xgboost` fails |

## 2. Create the environment

```bash
cd fraud-detection-platform
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .                   # makes the fraud_detection package importable
cp .env.example .env               # local settings; never commit .env
```

## 3. Get the data

The data is **not** in this repository. Follow [dataset.md](dataset.md):

1. Sign in to Kaggle, open the
   [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/competitions/ieee-fraud-detection),
   read its rules and accept them. Check that your intended use is permitted.
2. Download the files and place them in `data/raw/`:

   ```
   data/raw/train_transaction.csv   required
   data/raw/train_identity.csv      required
   data/raw/test_transaction.csv    optional (drift monitoring, event replay)
   data/raw/test_identity.csv       optional
   data/raw/sample_submission.csv   optional
   ```

3. Check them:

   ```bash
   python -m fraud_detection.data.acquisition
   ```

   It prints each file's state and ends with `READY` or `SETUP REQUIRED` (exit code 0 or 1).

## 4. Validate and explore the data (needs data)

```bash
python -m fraud_detection.analysis.run_eda      # about 2 minutes
```

This runs the data-quality checks and exploratory analysis, caches the merged data in
`data/interim/`, and writes tables, figures and `reports/data_quality_report.md`. Add
`--refresh-cache` to rebuild the cache from the raw files.

## 5. Build features and train the model (needs data)

```bash
python -m fraud_detection.models.experiment --quick   # smoke test, about 4 minutes; saves no model
python -m fraud_detection.models.experiment           # full run, about 1 hour on a 10-core laptop
```

The full run builds the features, compares the candidate models on the validation window,
calibrates, sets the review threshold, scores the holdout once, and saves the pipeline to
`models/<version>/`. Results go to `reports/model/` and runs are logged to MLflow
(`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`). Feature engineering is part of
this step; see [feature_catalog.md](feature_catalog.md).

Optional explanation reports (needs a model):

```bash
python -m fraud_detection.explainability.run_explain   # about 5 minutes
```

## 6. Load and score the transaction store (needs data and a model)

```bash
export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db
python -m fraud_detection.serving.load_history --create-schema
python -m fraud_detection.serving.batch --window train --window validation --window holdout --window test
python -m fraud_detection.monitoring.run_monitoring
```

`load_history` loads the training and validation windows as scoring history. `batch` scores each
window and refuses to write the holdout unless it reproduces the model's stored PR-AUC.
`run_monitoring` writes the drift, missing-data and schema results to `reports/monitoring/`.

## 7. Start the API (needs a model and the store)

```bash
uvicorn api.main:app --port 8000
```

Open <http://localhost:8000/docs> for the interactive documentation. `GET /health` and
`GET /status` work without a model; `/status` reports `setup_required` until the data is
present. See [api.md](api.md).

## 8. Start the dashboard (needs a model and the store)

```bash
streamlit run dashboard/app.py         # http://localhost:8501
```

Start the API first if you want explanations served by it; otherwise the dashboard computes them
in-process. For a read-only demonstration, set `FRAUDLENS_MODE=demo` before starting either
service ([deployment.md](deployment.md)).

## 9. Run the tests

```bash
pytest                       # whole suite
pytest -m requires_data      # only the tests that need the real files
ruff check .
ruff format --check .
```

Unit tests use small synthetic data and run anywhere. Tests that need the Kaggle files, a
trained model or the scored store are **skipped with a stated reason** when those are absent.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `SETUP REQUIRED` from the acquisition check | A required file is missing or has unexpected headers. Check the names and location in step 3. |
| `ModuleNotFoundError: fraud_detection` | The package is not installed in the active environment. Activate `.venv` and run `pip install -e .`. |
| `import xgboost` fails on macOS | Install OpenMP: `brew install libomp`. |
| The dashboard or API says no model is available | Run the full experiment (step 5); `--quick` saves no model. |
| Pages say the store is missing or empty | Set `FRAUDLENS_DATABASE_URL` and run step 6. A relative SQLite path resolves against the project root. |
| The dashboard shows the scoring API as offline | The API is not running, or `FRAUDLENS_API_URL` points elsewhere. The dashboard still works and scores in-process. |
| The batch job refuses to write the holdout | The holdout no longer reproduces the stored PR-AUC, usually because the data or model changed. Retrain rather than bypass the check. |
| Memory errors during training or batch scoring | Close other applications or use a machine with more RAM; use `--quick` to check the pipeline on a sample. |

More commands: [execution.md](execution.md).
