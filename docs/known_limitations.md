# Known limitations

Everything below is known, documented and, where possible, measured. None of it is hidden in
the interface. See also the [model card](model_card.md#limitations-and-risks) and
[responsible use](responsible_use.md).

## Model

| Limitation | Evidence | Consequence |
|---|---|---|
| **Tree cap reached.** The selected XGBoost used all 3,000 trees; early stopping never triggered. | `models/<version>/metadata.json` | The model may be under-trained. Not re-tuned: the holdout has been scored once, and a new search would need a fresh untouched window. |
| **Weaker on unseen customers.** Holdout PR-AUC is lower for approximate customers never seen in training than for those seen before. | [model_card.md](model_card.md) | New customers are under-served; the customer key is itself a heuristic. |
| **Weak on product W** (no identity data): its PR-AUC is well below the other products'. | [model_card.md](model_card.md) | Most missed fraud is in W. |
| **Staleness.** PR-AUC is lower on the later holdout than on validation; the 30-day gap experiment measures the decay directly. | [methodology.md](methodology.md#1-data-splits--temporal-only) | Retraining on fresh labels is the main lever. |
| **Hypothetical costs.** The threshold minimises an assumed cost ($ per alert vs per missed fraud). | `threshold.json` (`status: HYPOTHETICAL`) | Under other costs the threshold moves a lot. |
| **Masked features.** Most inputs are provider-masked (V, C, D, M, id). | [data_dictionary.md](data_dictionary.md) | Reason codes can name the field, not what it means. |

## Data and monitoring

| Limitation | Evidence | Consequence |
|---|---|---|
| **No labels for the Kaggle test file.** | Dataset design | Performance on it is *awaiting labels*; only drift can be measured. |
| **Input drift on the test file:** a few time-delta and Vesta inputs drift, driven by lower missingness. | Monitoring run (`reports/monitoring/`, generated locally) | Scores on that period may be less reliable; cannot be confirmed without labels. |
| **Late-period score drift:** weekly score PSI rises at the end of the test period while the alert rate falls. | Monitoring run (generated locally) | Either fraud fell or the model under-scores the new traffic; unknown without labels. |
| **Unseen categories:** many browser, OS and identity values in the test file never occur in training. | Monitoring run (generated locally) | Encoded as *other*; the model can't use their detail. |
| **Delayed labels are simulated** by a delay rule on `TransactionDT`; the dataset has no label timestamps. | [monitoring.md](monitoring.md#methods) | The delay value is an assumption the user chooses. |
| **The dataset clock is relative.** `TransactionDT` is seconds from an undisclosed start. | [dataset.md](dataset.md) | Dates in the console are "Day N · HH:MM", never calendar dates. |

## System

| Limitation | Status |
|---|---|
| **PostgreSQL and Docker not verified.** Neither was installed on the development machine. Every test and run used SQLite through the same SQLAlchemy code. The PostgreSQL branches (`ON CONFLICT` upserts, schema in `database/schema.sql`) are written but not executed. | See [installation.md](installation.md#verifying-the-docker--postgresql-path) for the exact steps. |
| **No message broker.** Events are processed from a replay or a JSON-lines file, not Kafka. | Deliberate; see [monitoring.md](monitoring.md#event-processing). |
| **Replay is not live traffic.** Replayed events are historical Kaggle-test rows, labelled as a replay. | Run IDs start with `replay-`. |
| **No authentication** on the API or console, and no per-analyst permissions. | Local use only for writes. Public access must use `FRAUDLENS_MODE=demo`, which makes the store read-only ([deployment.md](deployment.md)). |
| **Single-process console.** Case updates are transactional, but two analysts editing the same case see last-write-wins (both writes are kept in the audit trail). | |
| **Scoring latency** about 140–160 ms median per transaction (history lookup + exact TreeSHAP over 3,000 trees). | Measured: API p50 142 ms, event replay mean 162 ms. |
| **Batch scoring memory:** peak about 5.7 GB for the test file. | Measured on a 16 GB machine. |
| **Evidently is listed in an early requirements file but not used.** Monitoring is implemented directly (PSI, missingness, schema) so every number is testable. | Line commented out in `requirements.txt`. |
