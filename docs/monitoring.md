# Monitoring guide

Monitoring answers two different questions, and FraudLens keeps them apart:

1. **Do the inputs and scores look like what the model was built on?** Drift, missingness and
   schema checks. These need no labels and can run the day a transaction arrives.
2. **Is the model still catching fraud?** Labelled performance. This needs confirmed outcomes,
   which arrive late (chargebacks take weeks). Until they arrive, the answer is *pending*, not
   an estimate.

Drift is a reason to look, not proof that accuracy has dropped.

## Running it

```bash
export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db
python -m fraud_detection.serving.batch --window train        # featurise the reference window
python -m fraud_detection.serving.batch --window validation
python -m fraud_detection.serving.batch --window holdout      # refuses to write if PR-AUC differs from the stored value
python -m fraud_detection.serving.batch --window test
python -m fraud_detection.monitoring.run_monitoring           # about 20 s
```

Batch scoring writes `data/processed/scored/<window>.parquet` (scores and the 30 monitored model
inputs), stores the predictions (source `batch`) and records a `scoring_runs` row. The monitoring
run reads those files and writes `reports/monitoring/`:

| File | Contents |
|---|---|
| `summary.json` | Per window: rows, days, input-drift status counts, score drift, labelled performance; thresholds used |
| `feature_drift.csv` / `feature_drift_weekly.csv` | PSI and missing share per monitored input, whole window and per 7-day period |
| `missingness.csv` / `missingness_weekly.csv` | Missing share of every raw column, reference vs window, flagged at a 10-point change |
| `score_drift.csv` | Score PSI, mean score, alert rate and band shares per 7-day period |
| `performance_weekly.csv` | Labelled metrics per 7-day period (labelled windows only) |
| `schema_check.json` | Missing/unexpected columns, type mismatches, unseen categorical values (Kaggle test file vs training) |

Model Operations in the console shows all of these and can re-run the report.

## Methods

**Population Stability Index (PSI).** `sum((cur% − ref%) · ln(cur% / ref%))` over bins fixed on the
**reference** data: deciles of its non-missing values for numeric inputs, the 20 most frequent
values plus *other* for categorical inputs, and always a separate *missing* bin, so a change in
missingness alone moves PSI. Empty bins are floored at 0.0001 to keep the value finite.
Thresholds, used as conventions rather than laws: **< 0.10 stable, 0.10–0.25 moderate, ≥ 0.25 major**.

**References.** Input drift is measured against the **training window** (days 1–120), the data
the model learned from. Score drift is measured against the **validation window** (days 120–152),
where the threshold was chosen, so the reference alert rate is the one the threshold was set for.

**Monitored inputs.** The 30 model inputs with the largest mean |SHAP| on the holdout explanation
sample (`reports/explainability/global_importance.csv`, generated locally). Missingness is checked on every raw column.

**Schema check.** Compares the incoming frame with the training dtypes: missing and unexpected
columns, values that can't be read as the training type, and the share of categorical values
never seen in training.

**Delayed labels.** A label counts as available at time `as_of` only when
`TransactionDT ≤ as_of − delay × 86,400`. Rows inside the delay window are *pending*. Results carry
a status: `awaiting_labels` (no labels yet; no metrics reported), `insufficient_labels` (fewer
than 30 confirmed frauds; too uncertain to report) or `ok`. The Performance & labels tab has a
simulator: choose an *as-of* day and a label delay and it shows what could honestly be reported
on that day.

## Event processing

`python -m fraud_detection.serving.events replay --limit 300` replays real Kaggle-test
transactions in time order as JSON events; `consume --file events.jsonl` processes a file of
events. Each event is validated with the API's request model, scored by the same `Scorer`,
written to the store (source `stream`) and logged in `event_log` with its status
(`scored`, `rejected`, `failed`), latency and — when a batch score exists — the batch score.

Recorded runs:

| Run | Events | Outcome |
|---|---|---|
| `replay-20261212-065202-fe01e8` | 300 real test transactions | 300 scored; max \|event − batch\| = 0.0; mean latency 162 ms |
| `file-20261212-065304-973118` | 4 deliberately invalid events | 4 rejected with field-level reasons (no input values logged) |

There is **no message broker.** A broker (Kafka or similar) would add an operational
dependency without changing what is demonstrated: validation, scoring, logging and agreement
with batch. The `EventProcessor` takes any iterable of events, so a consumer loop can feed it
without changes to scoring.

## Tests

`tests/unit/test_monitoring.py` checks PSI against a hand-computed value, the missing and
*other* bins, thresholds, missingness flags, the schema check, score drift, delayed-label
exclusion, `awaiting_labels` / `insufficient_labels`, and that labelled metrics equal a direct
computation on the matured rows. `tests/unit/test_events.py` covers validation, rejection
without echoing values, store failure followed by continued processing, and the batch comparison.
