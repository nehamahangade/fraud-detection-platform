# FraudLens

**End-to-end fraud detection and risk intelligence on the IEEE-CIS Fraud Detection dataset.**

FraudLens scores online card transactions for fraud risk, explains every score in plain
language, and gives investigators a six-page dashboard to review alerts and record decisions. It
covers the whole path from raw data to a working tool: data validation, feature engineering,
time-aware model selection, SHAP explanations, a scoring API, monitoring and an investigation
workflow.

## The problem

Card fraud is rare, costly and changes over time. A useful system has to:
- rank the few fraudulent transactions above the many legitimate ones;
- explain why a transaction was flagged, so a person can decide quickly;
- be honest about what it does not know, such as recent outcomes whose labels have not arrived.

## Objectives

- Rank transactions by calibrated fraud risk, so that reviewers see the riskiest first.
- Evaluate honestly: time-ordered splits, a holdout scored once, and no use of the unlabelled
  Kaggle test file for accuracy.
- Explain every score with reason codes an investigator can read.
- Serve the same model consistently through batch scoring, an API and an event processor.
- Monitor inputs and scores for drift, and report performance only where labels exist.
- Support the review itself with a case workflow and an audit trail.

The system prioritises transactions for **human review**; it does not decline them
automatically.

## Architecture and workflow

```
Kaggle files (obtained by the user)
  → acquisition check → load and join → data validation → exploratory analysis
  → feature engineering (row-level, strictly-past history, fitted on the training window only)
  → temporal split → model comparison on validation → calibration → review threshold
  → one locked score on the untouched holdout → persisted pipeline (models/<version>/)

The persisted pipeline is used by every scoring path:
  batch scoring · FastAPI /score · event replay
  → transaction store (SQLite tested; PostgreSQL schema written)
  → monitoring (drift, missing data, schema, delayed labels)
  → Streamlit dashboard (six pages) with an audited case workflow
```

Training, batch scoring, the API and event processing share one feature pipeline, so a
transaction gets the same score whichever path scores it. Details:
[architecture.md](docs/architecture.md).

## Data workflow

1. **Acquisition check:** confirms the Kaggle files are present and their headers match the
   expected schema; everything downstream reports *setup required* until they do.
2. **Load and join:** transaction and identity tables are left-joined (validated one-to-one) and
   sorted by time.
3. **Validation:** data-quality checks produce a report of errors and warnings, plus a
   missing-value analysis.
4. **Exploratory analysis:** rate tables with Wilson intervals, drift between periods,
   single-feature screens, duplicate and missing-pattern detection, and a leakage audit of
   random versus temporal splits.

## Feature engineering

- **Row-level:** log amount, cents and decimal precision, cyclic hour and weekday, email
  provider families, match-flag counts, device, OS and browser families, missing counts.
- **History:** velocity counts over 1 hour to 30 days, time since the previous transaction and
  amount relative to past amounts, per card and per approximate customer key. Only strictly
  earlier transactions are used.
- **Fitted on the training window only:** category vocabularies, frequency encodings, column
  drops (near-constant or near-duplicate) and missing-block indicators.
- Every model input matches exactly one documented spec, enforced by a test
  ([feature_catalog.md](docs/feature_catalog.md)).

## Dataset and access

FraudLens uses the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
competition data (Vesta Corporation, via Kaggle). **This repository does not include the data,
or any file, figure, table or result computed from it.** To run the pipeline, obtain the data
yourself from Kaggle, which requires accepting the competition rules, and check that your use
is permitted under them. See [dataset.md](docs/dataset.md).

Most fields are anonymised by the data provider. FraudLens labels them as anonymised and never
invents a business meaning for them ([data_dictionary.md](docs/data_dictionary.md)).

## Modelling and evaluation

- **Time-aware splits only.** The labelled file is split 70 / 15 / 15 % in time order into
  training, validation and holdout. Random splits are rejected by the config loader, and
  leakage checks fail the run instead of warning.
- **Candidates:** logistic regression, random forest, XGBoost and an unsupervised Isolation
  Forest, compared on validation PR-AUC under a selection rule fixed before any run.
- **Calibration and threshold:** probabilities are calibrated on validation. The review
  threshold minimises cost under **explicitly hypothetical** assumptions: a fixed cost per
  alert, and a missed fraud loses its amount.
- **One holdout score.** The holdout is scored once, after every choice is locked. Results
  include PR-AUC with a bootstrap interval, ROC-AUC, precision, recall and alert rate at the
  threshold, calibration error, and group results (product W, unseen customers).
- **Robustness:** rolling-origin stability folds, a 30-day gap experiment that measures model
  ageing, and cost sensitivity.

### Imbalanced classification

Fraud is a small minority of transactions, so the strategy is chosen empirically rather than
assumed:
- each supervised model is tried with no rebalancing, class weighting (`scale_pos_weight` for
  XGBoost) and random undersampling, and logistic regression also with SMOTE;
- samplers sit inside imbalanced-learn pipelines, so they only ever touch training rows;
- models are compared on PR-AUC, which reflects ranking of the rare class, rather than accuracy;
- probabilities are calibrated afterwards, because rebalancing distorts them.

PR-AUC is the headline metric because fraud is rare. The evaluation results are computed from
the competition data, so they are kept locally and not published here
([reports/README.md](reports/README.md)). Methodology: [methodology.md](docs/methodology.md),
[model_card.md](docs/model_card.md).

## Explainability

- **Exact TreeSHAP reason codes** for every score, in log-odds, which add up to the model output.
- **Readable labels** for every model input, with anonymised fields marked as such.
- **Plain-language summaries** for investigators, and a SHAP waterfall from the average
  transaction to the one under review.
- Global importance, family-level attribution, dependence plots and case studies.

Guide: [explainability.md](docs/explainability.md).

## Scoring API

A FastAPI service ([api.md](docs/api.md)) built on the persisted model:

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /status` | Liveness, data readiness, model and database state |
| `GET /model` | Loaded model version, calibration, threshold and risk bands |
| `POST /score`, `POST /score/batch` | Calibrated probability, risk band, review flag and reason codes |
| `GET /predictions/{id}` | Stored prediction for the loaded model |

Requests are validated strictly; unknown columns and the label are rejected. Scores use the
transaction's stored history, and tests check that API scores equal the batch scores.

## Dashboard

A six-page Streamlit console ([dashboard.md](docs/dashboard.md)):

| Page | What it does |
|---|---|
| **Command Center** | Volume, detection rate on labelled data, alerts by day and the newest high-risk transactions |
| **Transaction Explorer** | Search and filter every scored transaction; see its score, band and top reasons, re-scored live |
| **Investigation Workbench** | One case at a time: reasons, SHAP waterfall, decision form and the full case history |
| **Fraud Intelligence** | Where fraud concentrates over time and by product, amount, card and device, with 95% intervals |
| **Model Lab** | Performance curves, calibration, threshold trade-offs, feature importance and robustness checks |
| **Model Operations** | Service health, data drift, missing data, score stability, event processing and data checks |

Cases move from New through Under Review and Escalated to Resolved or False Positive; every
change is written to an audit trail. With `FRAUDLENS_MODE=demo` the store is opened read-only,
the API never stores a score, and the editing controls are removed
([deployment.md](docs/deployment.md)).

### Hosted demo (synthetic data)

The competition data and the model trained on it cannot be redistributed, so the hosted demo runs
on **synthetic data**: `dashboard/demo_app.py` generates artificial transactions in the same file
layout, runs the project's own pipeline on them (profiling, model selection, SHAP explanations,
batch scoring, monitoring, event replay) and opens the unchanged console read-only. Every page
says that its transactions, predictions, metrics and charts are artificially generated; none of
them are IEEE-CIS results, and the real data, model, database and reports are not part of the
demo. To run it locally: `streamlit run dashboard/demo_app.py` (the first start takes about a
minute).

## Monitoring and drift detection

- **Input drift:** Population Stability Index for the most important inputs, per window and
  per week.
- **Missing data and schema:** changes in missing share, expected columns and types, and
  category values never seen in training.
- **Score stability:** alert rate, band mix and score PSI over time.
- **Delayed labels:** performance is reported only where outcomes exist. The unlabelled Kaggle
  test period is shown as *awaiting labels*, never estimated.

Guide: [monitoring.md](docs/monitoring.md).

## Technology stack

| Area | Tools |
|---|---|
| Data and modelling | Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn |
| Explainability | SHAP (TreeSHAP) |
| Experiment tracking | MLflow |
| Storage | SQLAlchemy: SQLite (tested), PostgreSQL schema (not yet run) |
| Serving and dashboard | FastAPI, Streamlit, Plotly |
| Quality and packaging | pytest, Ruff, Docker Compose (not yet run) |

## Setup and execution

The full guide, with what each step needs, is [getting_started.md](docs/getting_started.md). In
short, with Python 3.11 and the Kaggle files placed in `data/raw/`:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m fraud_detection.data.acquisition          # check the data files
python -m fraud_detection.analysis.run_eda          # validation and exploratory analysis
python -m fraud_detection.models.experiment         # features, model selection, training
```

Then load and score the transaction store, and start the API (`uvicorn api.main:app`) and the
dashboard (`streamlit run dashboard/app.py`), as described in the guide. The local path uses
SQLite; Docker and PostgreSQL have not been run.

## Testing

```bash
pytest
ruff check . && ruff format --check .
```

Unit tests run on small synthetic data. Tests that need the Kaggle files, a trained model or the
scored store skip with a stated reason when those are absent.

## Project structure

```
api/                 FastAPI scoring service
dashboard/           Streamlit console: app, shared UI, six page views
src/fraud_detection/
  data/              acquisition check, loading, schema, validation
  analysis/          exploratory analysis and report figures
  features/          feature engineering, fitted pipeline, feature catalog, leakage guards
  models/            candidate models, experiment and model report
  evaluation/        metrics, calibration, evaluation plots
  explainability/    TreeSHAP reason codes and explanation reports
  serving/           scorer, batch scoring, transaction store, events, cases
  monitoring/        drift, missing-data, schema and delayed-label monitoring
database/schema.sql  PostgreSQL schema
configs/             project configuration
tests/               unit and integration tests (synthetic data; real-data tests skip without it)
docs/                technical documentation
```

## Documentation

- [Getting started](docs/getting_started.md) · [Dataset and access](docs/dataset.md) · [Data dictionary](docs/data_dictionary.md)
- [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) · [Feature catalog](docs/feature_catalog.md)
- [Model card](docs/model_card.md) · [Explainability](docs/explainability.md)
- [Scoring API](docs/api.md) · [Dashboard](docs/dashboard.md) · [Monitoring](docs/monitoring.md)
- [Operating modes and deployment](docs/deployment.md) · [Installation](docs/installation.md) · [Execution](docs/execution.md)
- [Known limitations](docs/known_limitations.md) · [Responsible use](docs/responsible_use.md)
- [Kaggle data and code compliance](docs/kaggle_data_and_code_compliance.md) · [Licensing review](docs/licensing_review.md)

## Limitations and responsible use

- **A score is a reason to look, not proof of fraud.** Fraud is rare, so a threshold set to
  catch most of it also flags many legitimate transactions; it trades missed fraud against
  review workload.
- **The Kaggle test set is unlabelled.** It is used only for scoring, drift monitoring and
  replay, never to estimate accuracy.
- **Anonymised features** limit explanations: they can say *which* input mattered, not what it
  means in business terms.
- **One dataset, one period.** The model describes this data and may not transfer to other
  merchants or time periods without revalidation.
- **Not production-proven.** Everything was tested with SQLite on a single machine. The
  PostgreSQL and Docker paths have not been run, and no cloud deployment exists.
- **No authentication.** Recording decisions is for local use only; any public deployment must
  run in read-only demo mode.
- **Not for decisions about people.** Scores must not drive automatic declines, credit or
  identity decisions ([responsible_use.md](docs/responsible_use.md)).

## License

The original code and documentation are released under the [MIT License](LICENSE), as the
competition rules require for publicly shared competition code
([licensing_review.md](docs/licensing_review.md)). The competition data and anything derived from
it are not part of this repository and are not covered by this license.
