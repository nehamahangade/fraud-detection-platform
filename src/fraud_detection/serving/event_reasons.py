"""Plain-language reasons for event-processing outcomes.

The event processor stores a short technical message for every rejected or failed event (field
location plus validator message, never the payload). This module turns that message into a
category and one sentence an analyst can read. The original message is kept unchanged in the
event log and stays available as a technical detail.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Outcome labels for the three event statuses.
OUTCOME_LABEL = {
    "scored": "Processed",
    "rejected": "Rejected (not scored)",
    "failed": "Processing failure",
}

INVALID_FORMAT = "Invalid event format"
INVALID_FIELDS = "Missing or invalid transaction fields"
INVALID_AMOUNT = "Invalid transaction amount"
INVALID_PRODUCT = "Invalid product category"
INVALID_ID = "Invalid transaction ID"
INVALID_TIME = "Invalid transaction time"
INVALID_EVENT_ID = "Missing or invalid event reference"
PROCESSING_FAILURE = "Processing failure"
OTHER = "Failed validation"

# Readable names for the top-level fields of the transaction contract.
_FIELD_NAMES = {
    "card1": "card identifier 1",
    "card2": "card identifier 2",
    "card3": "card identifier 3",
    "card4": "card network",
    "card5": "card identifier 5",
    "card6": "card type",
    "addr1": "billing region",
    "addr2": "billing country",
    "dist1": "distance 1",
    "dist2": "distance 2",
    "P_emaildomain": "purchaser email domain",
    "R_emaildomain": "recipient email domain",
    "DeviceType": "device type",
    "DeviceInfo": "device information",
}


@dataclass(frozen=True)
class EventReason:
    category: str
    explanation: str


def _field_and_message(part: str) -> tuple[str, str]:
    loc, _, msg = part.partition(":")
    if not msg:
        return "", part.strip()
    field = loc.strip().split(".")
    # "transaction.TransactionAmt" -> "TransactionAmt"; "event_id" stays "event_id"
    name = field[1] if len(field) > 1 and field[0] == "transaction" else field[0]
    return name, msg.strip()


def describe(error: str | None, status: str = "rejected") -> EventReason | None:
    """Category and plain explanation for an event's stored error message.

    Returns ``None`` for events without an error (processed events).
    """
    if status == "failed":
        return EventReason(
            PROCESSING_FAILURE,
            "The event passed validation, but scoring or saving the result did not complete.",
        )
    if not error:
        return None
    text = error.strip()
    if text.startswith("malformed event") or "JSONDecodeError" in text:
        return EventReason(INVALID_FORMAT, "The event could not be read as a structured record.")
    parts = [p for p in text.split(";") if p.strip()]
    field, msg = _field_and_message(parts[0])
    low = msg.lower()
    extra = len(parts) - 1
    more = f" {extra} further problem{'s' if extra != 1 else ''} in the same event." if extra else ""
    if field == "TransactionAmt":
        why = (
            "The amount must be a positive number."
            if "greater than" in low
            else ("The amount is missing or not a number.")
        )
        return EventReason(INVALID_AMOUNT, why + more)
    if field == "ProductCD":
        return EventReason(INVALID_PRODUCT, "The product category is not one of the five known codes." + more)
    if field == "TransactionID":
        return EventReason(INVALID_ID, "The transaction ID is missing or not a whole number." + more)
    if field == "TransactionDT":
        return EventReason(INVALID_TIME, "The transaction time is missing or not a valid number." + more)
    if field in ("event_id", "sent_at"):
        return EventReason(INVALID_EVENT_ID, "The event reference or send time is missing or invalid." + more)
    if field == "fields":
        why = (
            "The event includes a field the model does not recognise."
            if "unknown column" in low
            else "One of the additional transaction fields is missing or has the wrong type."
        )
        return EventReason(INVALID_FIELDS, why + more)
    if field in _FIELD_NAMES:
        return EventReason(INVALID_FIELDS, f"The {_FIELD_NAMES[field]} is missing or invalid." + more)
    if field == "transaction" or "field required" in low or "missing" in low:
        return EventReason(INVALID_FIELDS, "A required transaction field is missing or invalid." + more)
    return EventReason(OTHER, "The event did not pass validation." + more)
