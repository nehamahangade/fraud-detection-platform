# Scoring API

FastAPI service in `api/main.py`. Interactive OpenAPI docs are at `/docs` once the service runs.

The service scores transactions with the **persisted, evaluated model** (`models/<version>/`)
and returns a calibrated probability, a risk band, a review flag and reason codes. Scores are
for prioritising human review. They are not automated decisions.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness only. |
| GET | `/status` | Data files, latest model version, database connection state. |
| GET | `/model` | Loaded model: version, family, calibration, threshold, band definitions, holdout metrics, intended use. |
| POST | `/score?persist=true` | Score one transaction. |
| POST | `/score/batch?persist=true` | Score 1–500 transactions, processed in time order; results keep request order. |
| GET | `/predictions/{transaction_id}` | Stored prediction for the loaded model version. |

### Request (`TransactionIn`)

Contract column names from the IEEE-CIS data:

- Required: `TransactionID`, `TransactionDT`, `TransactionAmt`, `ProductCD`.
- Typed optional fields: `card1`–`card6`, `addr1`, `addr2`, `dist1`, `dist2`, `P_emaildomain`,
  `R_emaildomain`, `DeviceType`, `DeviceInfo`.
- Everything else goes in `fields`: `C1`–`C14`, `D1`–`D15`, `M1`–`M9`, `V1`–`V339`, `id_01`–`id_38`.
- Unknown columns, the label `isFraud`, extra top-level keys, non-finite numbers, and M flags
  other than `"T"`/`"F"` are rejected with **422**.
- `has_identity` is derived the way the training join defines it: true if any device or
  identity field is present.

Illustrative request (made-up values in the contract format, not a dataset record):

```json
{"TransactionID": 9000001, "TransactionDT": 15811200, "TransactionAmt": 117.0, "ProductCD": "W",
 "card1": 9500, "card4": "visa", "card6": "debit", "addr1": 315, "P_emaildomain": "gmail.com",
 "fields": {"C1": 1, "D1": 0, "M4": "M0", "V258": 1}}
```

### Response (`ScoreResponse`)

| Field | Meaning |
|---|---|
| `fraud_probability` | Calibrated probability from the trained model. |
| `is_flagged` | `fraud_probability ≥ threshold`. The threshold was chosen on the validation window under the hypothetical cost model; see the model card. |
| `risk_band` | `low` below the threshold; above it, `elevated` < 0.5 ≤ `high` < 0.8 ≤ `critical`. |
| `reasons` | Top TreeSHAP contributions in plain language (features that raised and lowered the score). These are model attributions, not causes. |
| `history_rows_used` | Earlier transactions on the same card read from the store. |
| `persisted` | Whether the transaction and prediction were written to the store. |
| `base_log_odds`, `model_log_odds` | The model's average output and this transaction's output, in log-odds before calibration. With `other_inputs_log_odds` and the reasons' `shap_log_odds` they add up exactly (TreeSHAP), which is what the console's waterfall draws. |

Predictions written through the API are stored with `source = api`; batch scoring writes
`batch` and the event processor `stream`. With `persist=false` nothing is written: the console
uses this to re-score a stored transaction and show that the result equals the stored score.

### Errors

| Code | When |
|---|---|
| 422 | Request fails validation. |
| 503 | No trained model, the model failed to load, or the transaction store is unavailable. The message says which. It never includes connection strings or credentials. |
| 404 | `/predictions/{id}`: no stored prediction for that transaction and model version. |

## Why scoring needs the database

The model uses history features: counts in the previous 1 h/24 h/7 d/30 d, the time since the
previous transaction, and the amount compared with earlier amounts. Each has four keys: card;
card + region; card + email domain; card + region + account-start day. A single request doesn't
contain that history, so the scorer reads the earlier transactions of the same `card1` from the
`transactions` table. Every key starts with `card1`, so those rows are the complete input.
Same-second rows are excluded, exactly as in training.

If the store were missing, the features would quietly look like "no history". That is a
different input from the one the model was evaluated on. The API returns 503 instead of a
degraded score.

Consequences:

- Scores match offline scores only when the store holds the same history.
  `tests/unit/test_serving.py::test_online_scores_equal_offline_scores` asserts equality to 1e-6.
- With `persist=true`, every scored transaction becomes history for later ones, as in a live feed.
- Latency grows with the number of earlier transactions on the card; busy `card1` values have
  thousands of earlier rows. Measured on an Apple M4 laptop with a local SQLite store
  holding the train and validation transactions:
  - **Single requests** (300 sequential holdout transactions over HTTP): median 181 ms,
    p95 244 ms, max 495 ms.
  - **Batch:** 50 transactions in 9.1 s.
  - **Where the time goes** on a busy card: about 50 ms reading history, 45 ms TreeSHAP over
    3,000 trees, 25 ms transform and model, and the rest feature computation.
  - These are measurements on one machine, not a service-level claim.

### Verified end to end

On the real model, 350 holdout transactions were sent over HTTP in time order. The API's
probabilities equal the offline probabilities exactly (max |Δ| 0.0). Batch order is preserved,
stored predictions round-trip, and invalid requests return 422. The test
`tests/integration/test_serving_consistency.py` repeats this check for 40 holdout transactions
on every test run.

## Database

- PostgreSQL schema: `database/schema.sql` (schema `fraudlens`). The tables are
  `transactions`, `model_versions`, `predictions` and `investigation_cases`.
- SQLAlchemy Core mirror: `src/fraud_detection/serving/store.py`.
- Connection: `POSTGRES_*` variables, or a full URL in `FRAUDLENS_DATABASE_URL`, which takes
  precedence. A local file such as `FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db` works
  without PostgreSQL; the API creates its tables automatically for SQLite only.
- Seed history: `python -m fraud_detection.serving.load_history --create-schema` loads the train
  and validation windows (the period before the holdout) with their labels. API-scored
  transactions are stored with `split='live'` and no label.
- Every prediction row references a `model_versions` row. The model version is registered on
  first use, together with its holdout metrics.

## Running it

```bash
export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db
python -m fraud_detection.serving.load_history --create-schema
uvicorn api.main:app --reload
curl -s localhost:8000/status
```

With Docker: `docker compose up --build` starts PostgreSQL, applies `database/schema.sql`, and
starts the API. Then load the history into PostgreSQL:

```bash
docker compose run --rm api python -m fraud_detection.serving.load_history
```

`schema.sql` is applied only when the database volume is first created. A volume created
with an earlier version of the schema lacks the `transactions.d1` column and the `live` split value. Recreate it with
`docker compose down -v`, which deletes the stored data, or apply the change by hand.
**Status:** the Docker/PostgreSQL path has not been run on the development machine, which has
no Docker or PostgreSQL installed. The store code is exercised against SQLite in the tests.

## Not production-ready

This is a portfolio service, not a hardened deployment. For public access, run it with
`FRAUDLENS_MODE=demo`: `/score` and `/score/batch` then never store anything, whatever `persist` says
([deployment.md](deployment.md)). It has:

- no authentication, rate limiting or TLS;
- no request tracing;
- single-process model loading;
- no model-version switching beyond restart or `reset_runtime()`;
- no service metrics or alerting of its own; data and model monitoring runs as a separate batch
  job ([monitoring.md](monitoring.md)).
