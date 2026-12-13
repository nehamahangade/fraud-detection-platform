# Streaming

Event processing is implemented in `src/fraud_detection/serving/events.py`, without a message
broker:

```bash
export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db
python -m fraud_detection.serving.events replay --limit 300     # real Kaggle-test rows, in time order
python -m fraud_detection.serving.events consume --file events.jsonl
```

Each event is validated with the API's request model, scored by the same scorer, stored and
logged in `event_log`. Replayed events are historical transactions, labelled as a replay, not
live traffic. A broker such as Kafka was not added: it would add an operational dependency
without changing what is shown. See [docs/monitoring.md](../docs/monitoring.md#event-processing).
