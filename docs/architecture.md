# Architecture

```
            ┌───────────────────────────── offline / batch ─────────────────────────────┐
 data/raw/  │ acquisition check → load + join → validate → features → temporal split    │
 (Kaggle,   │   → train / select (validation) → calibrate → threshold → holdout once    │
 read-only) │                    MLflow ◄── params, metrics      models/<version>/ ◄──┐ │
            └───────────────────────────────────────────────────────────────────────┼─┘
                                         one persisted pipeline (builder, model,       │
                                         calibrator, threshold) loaded by every path ──┘
            ┌────────────────────────── scoring paths (same Scorer features) ───────────┐
            │ serving.batch      window → history_rows + feature_rows → model → parquet │
            │ api/main.py        POST /score  → history from store → model + TreeSHAP   │
            │ serving.events     replay / JSON-lines → validate → Scorer → event_log    │
            └───────────────┬───────────────────────────────┬───────────────────────────┘
                            ▼                               ▼
     data/processed/scored/*.parquet        transaction store (SQLite or PostgreSQL)
            │                               transactions · predictions (batch/api/stream)
            ▼                               model_versions · investigation_cases
     monitoring.run_monitoring              case_events · scoring_runs · event_log
     PSI, missingness, schema,                      ▲              ▲
     score drift, delayed labels                    │ reads        │ case actions
            │ reports/monitoring/                   │              │
            └──────────────────────► Streamlit console (6 pages) ──┘ ── /score?persist=false ─► API
```

## Components

| Component | Location | Responsibility | Status |
|---|---|---|---|
| Config | `src/fraud_detection/config.py`, `configs/config.yaml` | One place for paths, seed, split fractions and cost assumptions. Env overrides via `.env`. Rejects non-temporal validation. | Built |
| Logging | `logging_utils.py` | structlog. Readable locally, JSON in containers (`FRAUDLENS_LOG_JSON`). | Built |
| Data contract | `data/schema.py` | Column lists, categorical declarations, feature families, header normalisation. | Built |
| Acquisition | `data/acquisition.py` | Detects and header-checks raw files. Drives the `setup_required` state everywhere. | Built |
| Loading | `data/loading.py` | Left join of transaction and identity (validated one-to-one), time-sorted, memory downcast. | Built |
| Validation | `data/validation.py` | Data-quality checks as a report of errors and warnings, plus missing-value analysis. | Built |
| Leakage guards | `features/leakage.py` | Hard failures on target or ID in features and on overlapping time windows. | Built |
| Analysis | `analysis/` (`stats`, `quality`, `eda`, `leakage_audit`, `plots`, `run_eda`) | Wilson-interval rate tables, PSI, single-feature AUC screen, column profiling, duplicate and missingness-pattern detection, entity-overlap leakage audit, report figures, and the orchestrating EDA run. | Built (Phase 2) |
| Features | `features/` (`engineering`, `pipeline`, `definitions`, `leakage`) | Stateless row and strictly-past history features (`build_feature_frame`); `FeatureBuilder` learns vocabularies, frequency maps, column drops and missingness blocks from the training window only; a documented spec for every output column. | Built (Phase 3) |
| Models / evaluation | `models/` (`zoo`, `experiment`), `evaluation/` (`metrics`, `calibration`, `plots`) | Logistic regression, random forest, XGBoost and Isolation Forest with imbalance strategies inside imblearn pipelines; locked selection; calibration; cost-based threshold; holdout, segment, stability and gap analyses; MLflow tracking; persistence. | Built (Phase 3) |
| Explainability | `explainability/` (`explain`, `plots`, `run_explain`) | Exact TreeSHAP with additivity checks, family and missingness attribution, plain-language reason codes, figures and rule-selected case studies. | Built (Phase 4) |
| Model registry | `models/registry.py` | Loads a persisted version (builder, pipeline, calibrator, threshold, metadata) for explainability and serving. | Built (Phase 5) |
| Serving | `serving/` (`schemas`, `store`, `scorer`, `load_history`, `batch`, `events`, `cases`), `api/main.py` | Validated requests; history-aware scoring identical to offline (`history_rows` + `feature_rows` shared by API, batch and events); risk bands; reason codes; batch scoring of whole windows with a holdout PR-AUC check before anything is written; event processing with an audit log; the investigation-case workflow. | Built |
| Database | `database/schema.sql`, mirrored in `serving/store.py` | Transactions (also the history source for scoring), model versions, predictions with their source, investigation cases and their event trail, batch scoring runs, event log. | Built; run on SQLite. PostgreSQL path written, not executed (no server on the build machine) |
| Console | `dashboard/` (`app.py`, `backend.py`, `ui.py`, `views/`) | Six pages: Command Center, Transaction Explorer, Investigation Workbench, Fraud Intelligence, Model Lab, Model Operations. See [dashboard.md](dashboard.md). | Built |
| Monitoring | `monitoring/` (`drift`, `performance`, `run_monitoring`) | PSI input and score drift, missingness change, schema and unseen-category checks, labelled performance under a label delay. See [monitoring.md](monitoring.md). | Built |
| Event processing | `serving/events.py` | Replay of real Kaggle-test rows or a JSON-lines file, validated and scored one event at a time; no broker. | Built (no Kafka) |

## Design decisions

- **Library first, notebooks second.** Everything a notebook does is a function in
  `src/fraud_detection`, so it is tested and reused by the API.
- **One fitted pipeline per version.** `models/<version>/` holds the fitted `FeatureBuilder`,
  the model pipeline (any model-specific preprocessing inside), the calibrator, the threshold
  and metadata. Serving loads exactly these, so it can't drift away from training. Scoring is
  `build_feature_frame` (raw + history) → `FeatureBuilder.transform` → model → calibrator → threshold.
- **History needs history.** Velocity features for a transaction are computed from earlier
  transactions only. A scorer must therefore see the recent transaction stream, not a single
  row. The API, batch scorer and event processor all compute history through the same two
  functions (`history_rows`, `feature_rows`), and tests assert they equal the offline frame.
- **Parquet for the analytic frame, Postgres for the operational slice.** The 434-column feature
  frame lives in `data/processed/` as parquet. Postgres holds what investigators filter and act on.
- **Status is a first-class output.** Data and model readiness are reported by the API and the
  console, so a missing dataset is obvious and never hidden.
- **Cases are written by people only.** No code path derives an analyst decision from a score;
  every status change and note is appended to `case_events`.
- **Monitoring without labels says so.** Unlabelled periods report drift and `awaiting_labels`,
  never estimated accuracy.
