# Operating modes and deployment

FraudLens runs in one of two modes, set by the `FRAUDLENS_MODE` environment variable.

| Mode | `FRAUDLENS_MODE` | Who it is for | Writes to the shared store |
|---|---|---|---|
| Local development | `local` (default) | You, on your own machine | Allowed: decisions, notes, case status, API scores, batch scoring, event processing, monitoring runs |
| Public demonstration | `demo` (must be set explicitly) | Anonymous visitors | None. Everything is read-only |

Unset, FraudLens runs in `local` mode, so the development workflow is unchanged. Any value other
than `local` or `demo` stops the application at start-up with a configuration error, so a typo
can never leave writes enabled by accident.

There is **no authentication** in either mode. Demo mode makes anonymous access harmless by
making it read-only; it does not identify anyone.

## What demo mode does

Demo mode is enforced in the backend, in three layers. Hiding buttons is only the last of them.

1. **The database refuses writes.**
   - In demo mode the store is opened read-only by the database itself. SQLite files are opened
     with `mode=ro`. PostgreSQL sessions start with `default_transaction_read_only=on`.
   - Any `INSERT`, `UPDATE` or `DELETE` through the application's engine fails, even on a code
     path that skipped the checks below.
   - Code: `make_engine` in `src/fraud_detection/serving/store.py`.
2. **Every write path checks the mode first.**
   - `require_writable()` (`src/fraud_detection/config.py`) raises `ReadOnlyModeError` before
     any write starts.
   - It is called by:
     - `CaseStore.update`: decisions, notes, status changes, reopening;
     - every write method of `TransactionStore`;
     - the batch-scoring, history-loading, event-processing and monitoring commands.
   - The API turns `ReadOnlyModeError` into HTTP 403.
3. **The scoring API never stores anything.**
   - `POST /score` and `POST /score/batch` still score and explain transactions, but in demo mode
     they ignore `persist=true` and always answer `"persisted": false`.
   - At start-up the API neither creates tables nor registers the model version.
   - `GET /status` reports `"mode": "demo"`.

In the dashboard:
- Every page header shows a small **Demo — Read Only** mark.
- In the Investigation Workbench, a short notice replaces the decision form.
- In Model Operations, a note replaces the *Re-run monitoring report* button.
- Existing predictions, explanations, cases and their history stay readable.

## Running each mode locally

```bash
# local development (default): full investigation workflow
export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db
streamlit run dashboard/app.py

# public demonstration: same data, read-only
FRAUDLENS_MODE=demo FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db \
  streamlit run dashboard/app.py
FRAUDLENS_MODE=demo FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db \
  uvicorn api.main:app --port 8000
```

## Hosted synthetic demo

`dashboard/demo_app.py` is the entry point for hosting the console without any competition data,
for example on Streamlit Community Cloud. On its first start it builds a synthetic dataset, a demo
model trained only on that data, a transaction store and the saved reports in a temporary folder
(`fraud_detection.demo.build`; about a minute locally), then runs the console in demo mode on
them. Every page shows a synthetic-data notice. Its dependencies are listed in
`dashboard/requirements.txt`, which the hosting service reads because it sits next to the entry
point.

## Production database configuration (public demo)

> **Data restrictions come first.** The transaction store holds rows of the Kaggle competition
> data and scores computed from them. Hosting it where others can see it redistributes that
> data. Do not run a public demonstration on it unless the competition rules permit it
> ([kaggle_data_and_code_compliance.md](kaggle_data_and_code_compliance.md)). No public
> demonstration has been deployed.

For a public demonstration, use defence in depth: demo mode, plus database credentials that can
only read.

**PostgreSQL** (recommended for anything shared):
1. Create the schema with `database/schema.sql` and load the data with an owner account,
   from a trusted machine.
2. Create a separate read-only login for the public app:
   ```sql
   CREATE ROLE fraudlens_demo LOGIN PASSWORD '<long random value>';
   GRANT CONNECT ON DATABASE fraudlens TO fraudlens_demo;
   GRANT USAGE ON SCHEMA fraudlens TO fraudlens_demo;
   GRANT SELECT ON ALL TABLES IN SCHEMA fraudlens TO fraudlens_demo;
   ALTER ROLE fraudlens_demo SET default_transaction_read_only = on;
   ```
3. Give the public app only that login and set `FRAUDLENS_MODE=demo`. Pass the credentials as
   environment variables or as the hosting platform's secrets:
   - `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`
   - `POSTGRES_USER=fraudlens_demo`
   - `POSTGRES_PASSWORD`
4. Do not use the owner account in the public app. Never commit `.env`.

**SQLite** (a single-server demo only):
- Ship a copy of `data/processed/fraudlens.db` (subject to the data restrictions above) and set
  `FRAUDLENS_DATABASE_URL=sqlite:///<path>` and `FRAUDLENS_MODE=demo`.
- Making the file read-only at the file-system level as well (`chmod a-w`) adds a second layer.
- A host with a temporary disk resets the file on every restart. That is harmless in demo mode,
  because nothing is written.

## docker-compose

Ports:
- `postgres` publishes no port. The `api` and `dashboard` reach it on the compose network.
  For a shell, use `docker compose exec postgres psql -U fraudlens fraudlens`.
- `mlflow` is published on `127.0.0.1:5000` only.
- `api` and `dashboard` are published on `${FRAUDLENS_BIND:-127.0.0.1}`, so by default only
  this machine can reach them. For a public demo, keep that default and put a TLS reverse proxy
  in front of the dashboard, rather than binding to `0.0.0.0`.

Configuration:
- `FRAUDLENS_MODE` is passed to every service (default `local`).
- Credentials come from `.env`. `POSTGRES_PASSWORD` is required, and compose refuses to start
  without it.
- The compose file contains no secrets. `.env.example` holds placeholders only.

**Not tested:**
- The Docker and PostgreSQL paths have not been run. The development machine has no Docker
  or PostgreSQL installed. The compose file was checked only to parse as valid YAML.
- The read-only PostgreSQL role above follows PostgreSQL's documented behaviour, but has not
  been run here.
- Demo mode is tested against SQLite: `tests/unit/test_operating_mode.py`.

## Still missing before a multi-user deployment with writes

Demo mode is for a read-only showcase. Saving decisions in a shared deployment still needs:
- authentication, with the analyst name taken from the signed-in user;
- protection against two analysts overwriting each other's save;
- a database role that can append to `case_events` but not update or delete it.

See [known_limitations.md](known_limitations.md).
