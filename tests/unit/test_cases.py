"""Investigation workflow: status/decision rules and the audit trail (SQLite)."""

from __future__ import annotations

import pytest

from fraud_detection.serving.cases import CaseError, CaseStore, check_update
from fraud_detection.serving.store import TransactionStore


@pytest.fixture
def cases(tmp_path):
    s = TransactionStore.from_url(f"sqlite:///{tmp_path / 'cases.db'}")
    s.create_schema()
    return CaseStore(s.engine)


@pytest.mark.parametrize(
    ("status", "decision", "stored"),
    [
        ("under_review", None, None),
        ("escalated", None, None),
        ("resolved", "confirmed_fraud", "confirmed_fraud"),
        ("resolved", "inconclusive", "inconclusive"),
        ("false_positive", None, "legitimate"),
        ("false_positive", "legitimate", "legitimate"),
    ],
)
def test_valid_combinations(status, decision, stored):
    assert check_update(status, decision) == stored


@pytest.mark.parametrize(
    ("status", "decision"),
    [
        ("resolved", None),  # resolving needs a decision
        ("resolved", "legitimate"),  # legitimate is recorded as False Positive
        ("false_positive", "confirmed_fraud"),
        ("under_review", "confirmed_fraud"),  # open cases carry no decision
        ("closed", None),
        ("resolved", "maybe"),
    ],
)
def test_invalid_combinations(status, decision):
    with pytest.raises(CaseError):
        check_update(status, decision)


def test_a_flagged_transaction_without_a_record_is_new(cases):
    assert cases.get(1) is None
    assert cases.history(1).empty


def test_full_workflow_is_audited(cases):
    cases.update(7, analyst="ana", status="under_review", note="checking card history", model_version="v1")
    cases.update(7, analyst="ana", status="escalated")
    cases.update(7, analyst="lead", note="customer contacted")
    rec = cases.update(7, analyst="lead", status="resolved", decision="confirmed_fraud")
    assert rec["status"] == "resolved" and rec["analyst_decision"] == "confirmed_fraud"
    assert rec["assignee"] == "lead" and rec["model_version"] == "v1"
    h = cases.history(7)
    assert list(h["action"]) == ["status_change", "status_change", "note", "status_change"]
    assert list(h["to_status"]) == ["under_review", "escalated", "escalated", "resolved"]
    assert h.loc[2, "note"] == "customer contacted"
    assert cases.status_counts() == {"resolved": 1}
    assert cases.decision_counts() == {"confirmed_fraud": 1}


def test_note_on_a_resolved_case_keeps_its_decision(cases):
    cases.update(3, analyst="a", status="resolved", decision="inconclusive")
    rec = cases.update(3, analyst="a", note="follow-up")
    assert rec["analyst_decision"] == "inconclusive"


def test_reopening_clears_the_decision(cases):
    cases.update(4, analyst="a", status="false_positive")
    assert cases.get(4)["analyst_decision"] == "legitimate"
    rec = cases.update(4, analyst="a", status="under_review", note="new evidence")
    assert rec["status"] == "under_review" and rec["analyst_decision"] is None


def test_rejected_updates_write_nothing(cases):
    with pytest.raises(CaseError):
        cases.update(5, analyst="a", status="resolved")  # no decision
    with pytest.raises(CaseError):
        cases.update(5, analyst="", status="under_review")  # no analyst
    with pytest.raises(CaseError):
        cases.update(5, analyst="a")  # nothing to record
    with pytest.raises(CaseError):
        cases.update(5, analyst="a", note="x" * 2001)
    assert cases.get(5) is None and cases.history(5).empty
