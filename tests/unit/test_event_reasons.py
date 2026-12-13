"""Plain-language reasons for rejected and failed events."""

import json

import pytest

from fraud_detection.serving import event_reasons as er
from fraud_detection.serving.events import TransactionEvent, _validation_message


@pytest.mark.parametrize(
    ("error", "category"),
    [
        ("malformed event: JSONDecodeError", er.INVALID_FORMAT),
        ("transaction.fields: Value error, unknown column(s) in fields: ['V999']", er.INVALID_FIELDS),
        ("transaction.TransactionAmt: Input should be greater than 0", er.INVALID_AMOUNT),
        ("transaction.ProductCD: Input should be 'W', 'C', 'H', 'R' or 'S'", er.INVALID_PRODUCT),
        ("transaction.TransactionID: Field required", er.INVALID_ID),
        ("transaction.card4: Input should be a valid string", er.INVALID_FIELDS),
        ("event_id: String should have at least 1 character", er.INVALID_EVENT_ID),
        ("something unexpected", er.OTHER),
    ],
)
def test_stored_messages_map_to_plain_categories(error: str, category: str) -> None:
    r = er.describe(error)
    assert r is not None and r.category == category
    # the explanation is a sentence, never the raw validator text or a code identifier
    assert r.explanation.endswith(".")
    for raw in ("transaction.", "JSONDecodeError", "Value error", "Input should"):
        assert raw not in r.explanation


def test_amount_reason_says_what_is_expected() -> None:
    r = er.describe("transaction.TransactionAmt: Input should be greater than 0")
    assert r.explanation == "The amount must be a positive number."


def test_several_problems_are_counted() -> None:
    r = er.describe("transaction.TransactionAmt: Field required; transaction.ProductCD: Field required")
    assert r.category == er.INVALID_AMOUNT
    assert "1 further problem" in r.explanation


def test_processing_failure_is_distinct_from_rejection() -> None:
    r = er.describe("store error (OperationalError)", status="failed")
    assert r.category == er.PROCESSING_FAILURE
    assert er.OUTCOME_LABEL["failed"] != er.OUTCOME_LABEL["rejected"]
    assert "not scored" in er.OUTCOME_LABEL["rejected"]


def test_processed_events_have_no_reason() -> None:
    assert er.describe(None, status="scored") is None
    assert er.describe("", status="scored") is None


def test_real_validator_output_is_categorised() -> None:
    """Messages produced by the event processor itself map to the expected categories."""
    base = {"TransactionID": 1, "TransactionDT": 86_400, "TransactionAmt": 10.0, "ProductCD": "W"}
    cases = {
        er.INVALID_AMOUNT: {**base, "TransactionAmt": -5},
        er.INVALID_PRODUCT: {**base, "ProductCD": "Z"},
        er.INVALID_FIELDS: {**base, "fields": {"V999": 1}},
    }
    for category, tx in cases.items():
        with pytest.raises(Exception) as exc:
            TransactionEvent.model_validate_json(json.dumps({"event_id": "e1", "transaction": tx}))
        assert er.describe(_validation_message(exc.value)).category == category
