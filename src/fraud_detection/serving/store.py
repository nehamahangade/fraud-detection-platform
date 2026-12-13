"""Transaction store: the history the scorer needs, plus model-version and prediction logging.

The tables mirror ``database/schema.sql`` (PostgreSQL, schema ``fraudlens``). The same SQLAlchemy
Core definitions also run on SQLite, which is how the tests exercise this module when no
PostgreSQL server is available.

Why a store is required for scoring: velocity and amount-history features describe a
transaction relative to EARLIER transactions on the same card. All history keys start with
``card1``, so the earlier rows of that card are the complete input those features need.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from urllib.parse import quote

import numpy as np
import pandas as pd
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Table,
    Text,
    and_,
    create_engine,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.types import TIMESTAMP

from fraud_detection.config import get_settings, require_writable
from fraud_detection.data import schema

metadata = MetaData()
JSONType = JSON().with_variant(JSONB(), "postgresql")
NOW = text("CURRENT_TIMESTAMP")

transactions = Table(
    "transactions",
    metadata,
    Column("transaction_id", BigInteger, primary_key=True),
    # train / validation / holdout (labelled file, by time window), test (Kaggle test file,
    # no labels) or live (arrived through the API or the event processor)
    Column("split", Text, nullable=False, index=True),
    Column("transaction_dt", BigInteger, nullable=False, index=True),
    Column("amount", Numeric(12, 3), nullable=False),
    Column("product_cd", Text),
    Column("card1", Integer, index=True),
    Column("card4", Text),
    Column("card6", Text),
    Column("addr1", Integer),
    Column("d1", Float),
    Column("p_emaildomain", Text),
    Column("r_emaildomain", Text),
    Column("device_type", Text),
    Column("device_info", Text),
    Column("has_identity", Boolean, nullable=False),
    Column("is_fraud", SmallInteger),
)
model_versions = Table(
    "model_versions",
    metadata,
    Column("model_version", Text, primary_key=True),
    Column("mlflow_run_id", Text),
    Column("algorithm", Text, nullable=False),
    Column("trained_at", TIMESTAMP(timezone=True), nullable=False, server_default=NOW),
    Column("decision_threshold", Float, nullable=False),
    Column("metrics", JSONType),
    Column("notes", Text),
)
predictions = Table(
    "predictions",
    metadata,
    Column("transaction_id", BigInteger, primary_key=True),
    Column("model_version", Text, primary_key=True),
    Column("fraud_probability", Float, nullable=False),
    Column("risk_band", String(16), nullable=False),
    Column("is_flagged", Boolean, nullable=False),
    Column("top_reasons", JSONType),
    Column("scored_at", TIMESTAMP(timezone=True), nullable=False, server_default=NOW),
    Column("source", Text),  # batch / api / stream
    Index("ix_pred_prob", "model_version", "fraud_probability"),
)

#: Investigator workflow. A flagged transaction without a row here is a "new" alert.
CASE_STATUSES = ("new", "under_review", "escalated", "resolved", "false_positive")
CASE_DECISIONS = ("confirmed_fraud", "legitimate", "inconclusive")

investigation_cases = Table(
    "investigation_cases",
    metadata,
    Column("transaction_id", BigInteger, primary_key=True),
    Column("model_version", Text),
    Column("status", String(20), nullable=False),
    Column("analyst_decision", String(20)),
    Column("assignee", Text),
    Column("opened_at", TIMESTAMP(timezone=True), nullable=False),
    Column("updated_at", TIMESTAMP(timezone=True), nullable=False),
    Index("ix_case_status", "status"),
)
case_events = Table(
    "case_events",
    metadata,
    Column("event_id", Integer, primary_key=True, autoincrement=True),
    Column("transaction_id", BigInteger, nullable=False, index=True),
    Column("at", TIMESTAMP(timezone=True), nullable=False),
    Column("analyst", Text, nullable=False),
    Column("action", String(20), nullable=False),  # status_change / decision / note
    Column("from_status", String(20)),
    Column("to_status", String(20)),
    Column("decision", String(20)),
    Column("note", Text),
)

#: One row per batch scoring job (serving.batch).
scoring_runs = Table(
    "scoring_runs",
    metadata,
    Column("run_id", Integer, primary_key=True, autoincrement=True),
    Column("window", Text, nullable=False),
    Column("model_version", Text, nullable=False),
    Column("started_at", TIMESTAMP(timezone=True), nullable=False),
    Column("finished_at", TIMESTAMP(timezone=True), nullable=False),
    Column("rows", Integer, nullable=False),
    Column("flagged", Integer, nullable=False),
    Column("summary", JSONType),
)

#: One row per event handled by the event processor (serving.events), accepted or not.
event_log = Table(
    "event_log",
    metadata,
    Column("seq", Integer, primary_key=True, autoincrement=True),
    Column("run_id", Text, nullable=False, index=True),
    Column("event_id", Text),
    Column("transaction_id", BigInteger),
    Column("received_at", TIMESTAMP(timezone=True), nullable=False),
    Column("status", String(12), nullable=False),  # scored / rejected / failed
    Column("error", Text),
    Column("latency_ms", Float),
    Column("fraud_probability", Float),
    Column("risk_band", String(16)),
    Column("batch_probability", Float),  # the batch score of the same row, when one exists
)

#: transactions column -> contract column used to rebuild history rows.
HISTORY_COLUMNS = {
    "transaction_id": schema.ID_COL,
    "transaction_dt": schema.TIME_COL,
    "amount": schema.AMOUNT_COL,
    "card1": "card1",
    "addr1": "addr1",
    "d1": "D1",
    "p_emaildomain": "P_emaildomain",
}


def insert_ignore(engine: Engine, table: Table):
    """INSERT that skips rows whose primary key already exists (SQLite and PostgreSQL)."""
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        return pg_insert(table).on_conflict_do_nothing()
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    return sqlite_insert(table).on_conflict_do_nothing()


def upsert(engine: Engine, table: Table, keys: list[str], update_cols: list[str]):
    """INSERT ... ON CONFLICT (keys) DO UPDATE for SQLite and PostgreSQL."""
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as dialect_insert
    else:
        from sqlalchemy.dialects.sqlite import insert as dialect_insert
    stmt = dialect_insert(table)
    return stmt.on_conflict_do_update(index_elements=keys, set_={c: stmt.excluded[c] for c in update_cols})


def read_only_url(url: str) -> str:
    """The same SQLite database opened read-only by SQLite itself (``mode=ro``)."""
    prefix = "sqlite:///"
    path = url[len(prefix) :] if url.startswith(prefix) else ""
    if not path or path == ":memory:" or path.startswith("file:"):
        return url
    return f"{prefix}file:{quote(path)}?mode=ro&uri=true"


def make_engine(url: str, read_only: bool | None = None) -> Engine:
    """SQLAlchemy engine for the store.

    ``read_only`` defaults to the operating mode (FRAUDLENS_MODE=demo). A read-only engine is
    enforced by the database, not only by this code: SQLite files are opened with ``mode=ro`` and
    PostgreSQL sessions start with ``default_transaction_read_only``, so any write through this
    engine fails even if an application check were bypassed.
    """
    if read_only is None:
        read_only = get_settings().read_only
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("postgresql"):
        options = "-csearch_path=fraudlens,public"
        if read_only:
            options += " -cdefault_transaction_read_only=on"
        kwargs["connect_args"] = {"options": options, "connect_timeout": 3}
    elif read_only:
        url = read_only_url(url)
    return create_engine(url, **kwargs)


def _none(v):
    if v is None:
        return None
    if isinstance(v, float | np.floating) and np.isnan(v):
        return None
    if v is pd.NA:
        return None
    return v.item() if isinstance(v, np.generic) else v


def _int_or_none(v):
    v = _none(v)
    return None if v is None else int(round(float(v)))


def _txn_record(row: dict, split: str) -> dict:
    return {
        "transaction_id": int(row[schema.ID_COL]),
        "split": split,
        "transaction_dt": int(row[schema.TIME_COL]),
        "amount": float(row[schema.AMOUNT_COL]),
        "product_cd": _none(row.get("ProductCD")),
        "card1": _int_or_none(row.get("card1")),
        "card4": _none(row.get("card4")),
        "card6": _none(row.get("card6")),
        "addr1": _int_or_none(row.get("addr1")),
        "d1": _none(row.get("D1")),
        "p_emaildomain": _none(row.get("P_emaildomain")),
        "r_emaildomain": _none(row.get("R_emaildomain")),
        "device_type": _none(row.get("DeviceType")),
        "device_info": _none(row.get("DeviceInfo")),
        "has_identity": bool(row.get("has_identity", 0)),
        "is_fraud": _int_or_none(row.get(schema.TARGET_COL)),
    }


class TransactionStore:
    def __init__(self, engine: Engine):
        self.engine = engine

    @classmethod
    def from_url(cls, url: str) -> TransactionStore:
        return cls(make_engine(url))

    # ------------------------------------------------------------------ admin
    def create_schema(self) -> None:
        """Create tables if absent (SQLite/dev). PostgreSQL uses database/schema.sql."""
        require_writable("Creating the store schema")
        metadata.create_all(self.engine)

    def ping(self) -> None:
        with self.engine.connect() as c:
            c.execute(select(1))

    def count_transactions(self) -> int:
        with self.engine.connect() as c:
            return int(c.execute(select(text("count(*)")).select_from(transactions)).scalar_one())

    # ------------------------------------------------------------- history
    def load_history(self, frame: pd.DataFrame, split: str, chunk: int = 20_000) -> int:
        """Bulk-insert transactions (e.g. the labelled history) that later scores can look back on."""
        require_writable("Loading transaction history")
        n = 0
        cols = [
            c
            for c in frame.columns
            if c
            in {
                schema.ID_COL,
                schema.TIME_COL,
                schema.AMOUNT_COL,
                schema.TARGET_COL,
                "ProductCD",
                "card1",
                "card4",
                "card6",
                "addr1",
                "D1",
                "P_emaildomain",
                "R_emaildomain",
                "DeviceType",
                "DeviceInfo",
                "has_identity",
            }
        ]
        stmt = insert_ignore(self.engine, transactions)
        for start in range(0, len(frame), chunk):
            part = frame.iloc[start : start + chunk][cols]
            recs = [_txn_record(r, split) for r in part.to_dict("records")]
            with self.engine.begin() as c:
                c.execute(stmt, recs)  # rows already in the store are kept as they are
            n += len(recs)
        return n

    def save_batch_predictions(self, scored: pd.DataFrame, version: str, chunk: int = 20_000) -> int:
        """Bulk upsert batch scores (columns TransactionID, probability, band, flagged)."""
        require_writable("Saving batch predictions")
        stmt = upsert(
            self.engine,
            predictions,
            ["transaction_id", "model_version"],
            ["fraud_probability", "risk_band", "is_flagged", "scored_at", "source"],
        )
        now = datetime.now(UTC)
        n = 0
        for start in range(0, len(scored), chunk):
            part = scored.iloc[start : start + chunk]
            recs = [
                {
                    "transaction_id": int(t),
                    "model_version": version,
                    "fraud_probability": float(p),
                    "risk_band": b,
                    "is_flagged": bool(f),
                    "top_reasons": None,
                    "scored_at": now,
                    "source": "batch",
                }
                for t, p, b, f in zip(
                    part[schema.ID_COL], part["probability"], part["band"], part["flagged"], strict=True
                )
            ]
            with self.engine.begin() as c:
                c.execute(stmt, recs)
            n += len(recs)
        return n

    def record_scoring_run(self, **values) -> None:
        require_writable("Recording a scoring run")
        with self.engine.begin() as c:
            c.execute(insert(scoring_runs).values(**values))

    def history_for(self, card1: int | None, at_dt: int, exclude_id: int | None = None) -> pd.DataFrame:
        """Earlier-or-same-time rows for this card (same-second rows are excluded downstream)."""
        if card1 is None:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS.values()))
        cond = [transactions.c.card1 == int(card1), transactions.c.transaction_dt <= int(at_dt)]
        if exclude_id is not None:
            cond.append(transactions.c.transaction_id != int(exclude_id))
        q = select(*[transactions.c[k] for k in HISTORY_COLUMNS]).where(and_(*cond))
        with self.engine.connect() as c:
            df = pd.DataFrame(c.execute(q).fetchall(), columns=list(HISTORY_COLUMNS.values()))
        df[schema.AMOUNT_COL] = df[schema.AMOUNT_COL].astype(float)
        return df

    # ----------------------------------------------------------- logging
    def register_model(
        self, version: str, algorithm: str, threshold: float, metrics: dict, notes: str = ""
    ) -> None:
        require_writable("Registering a model version")
        with self.engine.begin() as c:
            exists = c.execute(
                select(model_versions.c.model_version).where(model_versions.c.model_version == version)
            ).first()
            if not exists:
                c.execute(
                    insert(model_versions).values(
                        model_version=version,
                        algorithm=algorithm,
                        decision_threshold=threshold,
                        metrics=json.loads(json.dumps(metrics, default=float)),
                        notes=notes,
                    )
                )

    def record_scored(
        self,
        row: dict,
        version: str,
        probability: float,
        band: str,
        flagged: bool,
        reasons: list[dict],
        source: str = "api",
    ) -> None:
        """Insert the transaction (if new) and its prediction in one database transaction."""
        require_writable("Storing a scored transaction")
        rec = _txn_record(row, "live")
        rec["is_fraud"] = None  # a label is never taken from a scoring request
        with self.engine.begin() as c:
            if not c.execute(
                select(transactions.c.transaction_id).where(
                    transactions.c.transaction_id == rec["transaction_id"]
                )
            ).first():
                c.execute(insert(transactions).values(**rec))
            values = {
                "fraud_probability": float(probability),
                "risk_band": band,
                "is_flagged": bool(flagged),
                "top_reasons": json.loads(json.dumps(reasons, default=float)),
                "scored_at": datetime.now(UTC),
                "source": source,
            }
            key = and_(
                predictions.c.transaction_id == rec["transaction_id"], predictions.c.model_version == version
            )
            if c.execute(select(predictions.c.transaction_id).where(key)).first():
                c.execute(update(predictions).where(key).values(**values))  # re-score: latest wins
            else:
                c.execute(
                    insert(predictions).values(
                        transaction_id=rec["transaction_id"], model_version=version, **values
                    )
                )

    def get_prediction(self, transaction_id: int, version: str) -> dict | None:
        with self.engine.connect() as c:
            r = c.execute(
                select(predictions).where(
                    and_(
                        predictions.c.transaction_id == transaction_id, predictions.c.model_version == version
                    )
                )
            ).first()
        return dict(r._mapping) if r else None
