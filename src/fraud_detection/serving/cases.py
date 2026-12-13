"""Investigation cases: analyst status, decision and notes, with an append-only audit trail.

A model score is a reason to look, not a finding. Nothing in this module derives a decision
from a score: ``analyst_decision`` is only ever set by a person through :meth:`CaseStore.update`.

Workflow
    new -> under_review -> escalated -> resolved | false_positive
Any status may be set from any other (re-opening is allowed and audited). Three rules keep the
record unambiguous:
    * a decision belongs to a closed case: open statuses (new, under_review, escalated) carry none,
      so re-opening a case clears its decision;
    * ``resolved`` needs an analyst decision of confirmed_fraud or inconclusive;
    * ``false_positive`` records the decision ``legitimate`` (and only that).
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import func, insert, select, update
from sqlalchemy.engine import Engine

from fraud_detection.config import require_writable
from fraud_detection.serving.store import (
    CASE_DECISIONS,
    CASE_STATUSES,
    case_events,
    investigation_cases,
)

STATUS_LABELS = {
    "new": "New",
    "under_review": "Under Review",
    "escalated": "Escalated",
    "resolved": "Resolved",
    "false_positive": "False Positive",
}
DECISION_LABELS = {
    "confirmed_fraud": "Confirmed fraud",
    "legitimate": "Legitimate",
    "inconclusive": "Inconclusive",
}
OPEN_STATUSES = ("new", "under_review", "escalated")
MAX_NOTE = 2000
MAX_ANALYST = 60


class CaseError(ValueError):
    """An update that would leave the case record inconsistent."""


def check_update(status: str, decision: str | None) -> str | None:
    """Validate a status/decision pair and return the decision to store."""
    if status not in CASE_STATUSES:
        raise CaseError(f"unknown status {status!r}")
    if decision is not None and decision not in CASE_DECISIONS:
        raise CaseError(f"unknown decision {decision!r}")
    if status == "false_positive":
        if decision not in (None, "legitimate"):
            raise CaseError("False Positive means the analyst found the transaction legitimate.")
        return "legitimate"
    if status in OPEN_STATUSES:
        if decision is not None:
            raise CaseError("A decision is recorded when the case is resolved or marked false positive.")
        return None
    if status == "resolved":
        if decision is None:
            raise CaseError("Resolving a case needs an analyst decision.")
        if decision == "legitimate":
            raise CaseError("A legitimate outcome is recorded with the False Positive status.")
    return decision


def _clean_text(value: str | None, limit: int, what: str) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) > limit:
        raise CaseError(f"{what} must be at most {limit} characters")
    return value or None


class CaseStore:
    def __init__(self, engine: Engine):
        self.engine = engine

    def get(self, transaction_id: int) -> dict | None:
        with self.engine.connect() as c:
            r = c.execute(
                select(investigation_cases).where(investigation_cases.c.transaction_id == int(transaction_id))
            ).first()
        return dict(r._mapping) if r else None

    def history(self, transaction_id: int) -> pd.DataFrame:
        q = (
            select(case_events)
            .where(case_events.c.transaction_id == int(transaction_id))
            .order_by(case_events.c.event_id)
        )
        with self.engine.connect() as c:
            rows = c.execute(q).fetchall()
        return pd.DataFrame(rows, columns=[col.name for col in case_events.columns])

    def update(
        self,
        transaction_id: int,
        *,
        analyst: str,
        status: str | None = None,
        decision: str | None = None,
        note: str | None = None,
        model_version: str | None = None,
    ) -> dict:
        """Apply a status/decision change and/or a note. Every change is written to case_events."""
        require_writable("Changing an investigation case")
        analyst = _clean_text(analyst, MAX_ANALYST, "analyst name")
        if not analyst:
            raise CaseError("an analyst name is required")
        note = _clean_text(note, MAX_NOTE, "note")
        current = self.get(transaction_id)
        old_status = current["status"] if current else "new"
        old_decision = current["analyst_decision"] if current else None
        new_status = status or old_status
        if decision is None and new_status not in OPEN_STATUSES and new_status == old_status:
            decision = old_decision  # e.g. a note on a resolved case keeps its decision
        new_decision = check_update(new_status, decision)
        changed = new_status != old_status or new_decision != old_decision
        if not changed and not note:
            raise CaseError("nothing to record: change the status or decision, or add a note")

        now = datetime.now(UTC)
        with self.engine.begin() as c:
            if current is None:
                c.execute(
                    insert(investigation_cases).values(
                        transaction_id=int(transaction_id),
                        model_version=model_version,
                        status=new_status,
                        analyst_decision=new_decision,
                        assignee=analyst,
                        opened_at=now,
                        updated_at=now,
                    )
                )
            else:
                c.execute(
                    update(investigation_cases)
                    .where(investigation_cases.c.transaction_id == int(transaction_id))
                    .values(
                        status=new_status, analyst_decision=new_decision, assignee=analyst, updated_at=now
                    )
                )
            if changed:
                c.execute(
                    insert(case_events).values(
                        transaction_id=int(transaction_id),
                        at=now,
                        analyst=analyst,
                        action="status_change" if new_status != old_status else "decision",
                        from_status=old_status,
                        to_status=new_status,
                        decision=new_decision,
                        note=note,
                    )
                )
            elif note:
                c.execute(
                    insert(case_events).values(
                        transaction_id=int(transaction_id),
                        at=now,
                        analyst=analyst,
                        action="note",
                        from_status=old_status,
                        to_status=old_status,
                        decision=old_decision,
                        note=note,
                    )
                )
        return self.get(transaction_id)

    def status_counts(self) -> dict[str, int]:
        q = select(investigation_cases.c.status, func.count()).group_by(investigation_cases.c.status)
        with self.engine.connect() as c:
            return {s: int(n) for s, n in c.execute(q).fetchall()}

    def decision_counts(self) -> dict[str, int]:
        q = (
            select(investigation_cases.c.analyst_decision, func.count())
            .where(investigation_cases.c.analyst_decision.is_not(None))
            .group_by(investigation_cases.c.analyst_decision)
        )
        with self.engine.connect() as c:
            return {s: int(n) for s, n in c.execute(q).fetchall()}
