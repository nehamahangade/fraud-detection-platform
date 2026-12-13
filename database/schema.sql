-- FraudLens PostgreSQL schema. Mirrored by src/fraud_detection/serving/store.py.
-- Applied automatically by the postgres container from /docker-entrypoint-initdb.d.

CREATE SCHEMA IF NOT EXISTS fraudlens;
SET search_path TO fraudlens;

-- Core transaction facts used by the console. The full 434-column feature frame lives in
-- parquet (data/processed); Postgres holds what investigators query and filter on.
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   BIGINT PRIMARY KEY,
    -- train / validation / holdout = time windows of the labelled file; test = Kaggle test file
    -- (no labels); live = arrived through the API or the event processor
    split            TEXT        NOT NULL CHECK (split IN ('train', 'validation', 'holdout', 'test', 'live')),
    transaction_dt   BIGINT      NOT NULL,          -- seconds from undisclosed reference
    amount           NUMERIC(12, 3) NOT NULL,
    product_cd       TEXT,
    card1            INTEGER,
    card4            TEXT,
    card6            TEXT,
    addr1            INTEGER,
    d1               DOUBLE PRECISION,               -- needed for the approximate-customer history key
    p_emaildomain    TEXT,
    r_emaildomain    TEXT,
    device_type      TEXT,
    device_info      TEXT,
    has_identity     BOOLEAN     NOT NULL,
    is_fraud         SMALLINT    CHECK (is_fraud IN (0, 1))   -- NULL for the unlabelled test split
);
CREATE INDEX IF NOT EXISTS ix_txn_dt    ON transactions (transaction_dt);
CREATE INDEX IF NOT EXISTS ix_txn_card1 ON transactions (card1);
CREATE INDEX IF NOT EXISTS ix_txn_split ON transactions (split);

-- Every model version that has produced scores.
CREATE TABLE IF NOT EXISTS model_versions (
    model_version    TEXT PRIMARY KEY,
    mlflow_run_id    TEXT,
    algorithm        TEXT        NOT NULL,
    trained_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    decision_threshold DOUBLE PRECISION NOT NULL,
    metrics          JSONB,                          -- measured on the temporal holdout only
    notes            TEXT
);

-- Scores produced by a real model. No row exists without a model_version.
CREATE TABLE IF NOT EXISTS predictions (
    transaction_id   BIGINT      NOT NULL REFERENCES transactions (transaction_id),
    model_version    TEXT        NOT NULL REFERENCES model_versions (model_version),
    fraud_probability DOUBLE PRECISION NOT NULL CHECK (fraud_probability BETWEEN 0 AND 1),
    risk_band        TEXT        NOT NULL CHECK (risk_band IN ('low', 'elevated', 'high', 'critical')),
    is_flagged       BOOLEAN     NOT NULL,
    top_reasons      JSONB,                          -- SHAP reason codes
    scored_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    source           TEXT,                           -- batch / api / stream
    PRIMARY KEY (transaction_id, model_version)
);
CREATE INDEX IF NOT EXISTS ix_pred_prob ON predictions (model_version, fraud_probability DESC);

-- Investigator workflow. A flagged transaction with no row here is a "new" alert. The model's
-- score is never stored as a decision: analyst_decision is set only by a person.
CREATE TABLE IF NOT EXISTS investigation_cases (
    transaction_id   BIGINT PRIMARY KEY REFERENCES transactions (transaction_id),
    model_version    TEXT        REFERENCES model_versions (model_version),
    status           VARCHAR(20) NOT NULL
                     CHECK (status IN ('new', 'under_review', 'escalated', 'resolved', 'false_positive')),
    analyst_decision VARCHAR(20) CHECK (analyst_decision IN ('confirmed_fraud', 'legitimate', 'inconclusive')),
    assignee         TEXT,
    opened_at        TIMESTAMPTZ NOT NULL,
    updated_at       TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_case_status ON investigation_cases (status);

-- Append-only audit trail of every analyst action.
CREATE TABLE IF NOT EXISTS case_events (
    event_id         BIGSERIAL PRIMARY KEY,
    transaction_id   BIGINT      NOT NULL REFERENCES investigation_cases (transaction_id),
    at               TIMESTAMPTZ NOT NULL,
    analyst          TEXT        NOT NULL,
    action           VARCHAR(20) NOT NULL,
    from_status      VARCHAR(20),
    to_status        VARCHAR(20),
    decision         VARCHAR(20),
    note             TEXT
);
CREATE INDEX IF NOT EXISTS ix_case_events_txn ON case_events (transaction_id);

-- One row per batch scoring job (python -m fraud_detection.serving.batch).
CREATE TABLE IF NOT EXISTS scoring_runs (
    run_id           BIGSERIAL PRIMARY KEY,
    "window"         TEXT        NOT NULL,
    model_version    TEXT        NOT NULL,
    started_at       TIMESTAMPTZ NOT NULL,
    finished_at      TIMESTAMPTZ NOT NULL,
    rows             INTEGER     NOT NULL,
    flagged          INTEGER     NOT NULL,
    summary          JSONB
);

-- One row per event handled by the event processor (python -m fraud_detection.serving.events).
CREATE TABLE IF NOT EXISTS event_log (
    seq              BIGSERIAL PRIMARY KEY,
    run_id           TEXT        NOT NULL,
    event_id         TEXT,
    transaction_id   BIGINT,
    received_at      TIMESTAMPTZ NOT NULL,
    status           VARCHAR(12) NOT NULL CHECK (status IN ('scored', 'rejected', 'failed')),
    error            TEXT,
    latency_ms       DOUBLE PRECISION,
    fraud_probability DOUBLE PRECISION,
    risk_band        VARCHAR(16),
    batch_probability DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS ix_event_log_run ON event_log (run_id);
