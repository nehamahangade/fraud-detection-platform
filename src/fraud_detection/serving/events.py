"""Transaction-event processing: ingest -> validate -> score -> log, one event at a time.

    python -m fraud_detection.serving.events replay [--limit 300] [--from-day N]
    python -m fraud_detection.serving.events consume --file events.jsonl

A lightweight event workflow without a message broker. Each event is a JSON object

    {"event_id": "...", "sent_at": "<ISO time, optional>", "transaction": {<API request body>}}

and is handled exactly like a call to ``POST /score``: the same request model validates it, the
same :class:`~fraud_detection.serving.scorer.Scorer` scores it and the prediction is written to
the store (source = ``stream``). Every event, accepted or not, gets an ``event_log`` row:

    scored    validated and scored; latency and score recorded
    rejected  failed validation (malformed JSON, unknown column, wrong type); never scored
    failed    valid but could not be scored or saved (e.g. store error); processing continues

``replay`` feeds real transactions from the Kaggle test file in time order. They were not
received live: the run is a replay of historical data, and it is labelled as such. When a batch
score exists for the same transaction, it is logged next to the event score, so every replay
also checks that the event path and the batch path agree.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import insert
from sqlalchemy.exc import SQLAlchemyError

from fraud_detection.config import get_settings, require_writable
from fraud_detection.data import schema
from fraud_detection.logging_utils import get_logger
from fraud_detection.serving.schemas import TransactionIn, payload_from_raw
from fraud_detection.serving.scorer import InputTypeError, Scorer
from fraud_detection.serving.store import TransactionStore, event_log

log = get_logger(__name__)
MAX_EVENT_BYTES = 200_000


class TransactionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1, max_length=100)
    sent_at: datetime | None = None
    transaction: TransactionIn


def _validation_message(e: ValidationError) -> str:
    """Field locations and messages only; input values are never echoed into the log."""
    parts = []
    for err in e.errors()[:5]:
        loc = ".".join(str(x) for x in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)[:500]


@dataclass
class RunStats:
    run_id: str
    scored: int = 0
    rejected: int = 0
    failed: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    batch_diffs: list[float] = field(default_factory=list)

    @property
    def processed(self) -> int:
        return self.scored + self.rejected + self.failed

    def summary(self) -> dict:
        lat = np.asarray(self.latencies_ms)
        return {
            "run_id": self.run_id,
            "processed": self.processed,
            "scored": self.scored,
            "rejected": self.rejected,
            "failed": self.failed,
            "latency_p50_ms": float(np.percentile(lat, 50)) if len(lat) else None,
            "latency_p95_ms": float(np.percentile(lat, 95)) if len(lat) else None,
            "compared_with_batch": len(self.batch_diffs),
            "max_abs_diff_vs_batch": float(max(self.batch_diffs)) if self.batch_diffs else None,
        }


class EventProcessor:
    def __init__(
        self, scorer: Scorer, store: TransactionStore, run_id: str | None = None, source: str = "events"
    ):
        require_writable("Event processing")
        self.scorer = scorer
        self.store = store
        self.version = scorer.bundle.version
        # the run id names the source (replay / file), so the console can label every run
        self.stats = RunStats(run_id or f"{source}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}")

    def _log(self, **values) -> None:
        values.setdefault("received_at", datetime.now(UTC))
        try:
            with self.store.engine.begin() as c:
                c.execute(insert(event_log).values(run_id=self.stats.run_id, **values))
        except SQLAlchemyError as e:  # observability must not stop processing; but say so
            log.error("event_log_write_failed", error=type(e).__name__)

    def handle(self, raw: str | bytes | dict) -> str:
        """Process one event and return its outcome (scored / rejected / failed)."""
        received = datetime.now(UTC)
        t0 = time.perf_counter()
        event_id = None
        try:
            if isinstance(raw, str | bytes):
                if len(raw) > MAX_EVENT_BYTES:
                    raise ValueError("event larger than 200 kB")
                raw = json.loads(raw)
            if isinstance(raw, dict):
                event_id = str(raw.get("event_id"))[:100] if raw.get("event_id") is not None else None
            ev = TransactionEvent.model_validate(raw)
        except ValidationError as e:
            return self._reject(event_id, received, _validation_message(e))
        except (ValueError, TypeError) as e:  # malformed JSON or not an object
            return self._reject(event_id, received, f"malformed event: {type(e).__name__}")

        row = ev.transaction.to_row()
        tid = ev.transaction.TransactionID
        try:
            prior = self.store.get_prediction(tid, self.version)
            batch_p = prior["fraud_probability"] if prior and prior.get("source") == "batch" else None
            s = self.scorer.score(row)
            self.store.record_scored(
                row, self.version, s.probability, s.band, s.flagged, s.reasons, source="stream"
            )
        except InputTypeError as e:
            return self._reject(ev.event_id, received, str(e)[:500], tid)
        except SQLAlchemyError as e:
            self.stats.failed += 1
            self._log(
                event_id=ev.event_id,
                transaction_id=tid,
                received_at=received,
                status="failed",
                error=f"store error ({type(e).__name__})",
            )
            log.error("event_failed", event_id=ev.event_id, error=type(e).__name__)
            return "failed"
        ms = (time.perf_counter() - t0) * 1000
        self.stats.scored += 1
        self.stats.latencies_ms.append(ms)
        if batch_p is not None:
            self.stats.batch_diffs.append(abs(batch_p - s.probability))
        self._log(
            event_id=ev.event_id,
            transaction_id=tid,
            received_at=received,
            status="scored",
            latency_ms=ms,
            fraud_probability=s.probability,
            risk_band=s.band,
            batch_probability=batch_p,
        )
        return "scored"

    def _reject(self, event_id, received, message: str, tid: int | None = None) -> str:
        self.stats.rejected += 1
        self._log(
            event_id=event_id, transaction_id=tid, received_at=received, status="rejected", error=message
        )
        log.warning("event_rejected", event_id=event_id, error=message)
        return "rejected"

    def run(self, events: Iterable) -> dict:
        for ev in events:
            self.handle(ev)
        out = self.stats.summary()
        log.info("event_run_done", **{k: v for k, v in out.items() if v is not None})
        return out


def read_jsonl(path: Path) -> Iterator[str]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield line


def replay_events(limit: int = 300, from_day: int | None = None, settings=None) -> Iterator[dict]:
    """Events built from real Kaggle-test transactions, in time order (a replay, not live data)."""
    s = settings or get_settings()
    raw = pd.read_parquet(s.processed_dir / "scored" / "test_raw.parquet")
    raw = raw.sort_values([schema.TIME_COL, schema.ID_COL], kind="mergesort")
    if from_day is not None:
        raw = raw[raw[schema.TIME_COL] >= from_day * 86_400]
    for rec in raw.head(limit).to_dict("records"):
        yield {
            "event_id": f"replay-{rec[schema.ID_COL]}",
            "sent_at": datetime.now(UTC).isoformat(),
            "transaction": payload_from_raw(rec),
        }


def _processor(source: str) -> EventProcessor:
    from fraud_detection.models.registry import load_bundle

    s = get_settings()
    if not (s.fraudlens_database_url or s.postgres_password):
        raise SystemExit("No database configured: set FRAUDLENS_DATABASE_URL or POSTGRES_PASSWORD.")
    store = TransactionStore.from_url(s.database_url)
    if s.database_url.startswith("sqlite"):
        store.create_schema()
    return EventProcessor(Scorer(load_bundle(), store), store, source=source)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Process transaction events")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="replay Kaggle-test transactions as events, in time order")
    r.add_argument("--limit", type=int, default=300)
    r.add_argument("--from-day", type=int, default=None)
    c = sub.add_parser("consume", help="process a JSON-lines file of events")
    c.add_argument("--file", type=Path, required=True)
    a = ap.parse_args()
    proc = _processor("replay" if a.cmd == "replay" else "file")
    src = replay_events(a.limit, a.from_day) if a.cmd == "replay" else read_jsonl(a.file)
    print(json.dumps(proc.run(src), indent=2))
