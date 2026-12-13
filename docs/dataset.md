# Dataset & acquisition guide

FraudLens uses the **IEEE-CIS Fraud Detection** dataset, released by Vesta Corporation through
the IEEE Computational Intelligence Society on Kaggle (2019). It contains real-world e-commerce
transactions with a binary fraud label.

**This repository does not include, redistribute, scrape or synthesize the data.** You obtain it
yourself under the competition's terms.

## Files

| File | Contents | Needed for |
|---|---|---|
| `train_transaction.csv` | Labelled transactions (`isFraud`) | Training — **required** |
| `train_identity.csv` | Identity/device attributes for a subset of training transactions | Training — **required** |
| `test_transaction.csv` | Unlabelled transactions from a later time period | Drift checks, streaming replay — optional |
| `test_identity.csv` | Identity attributes for test transactions (`id-01` style headers) | Optional |
| `sample_submission.csv` | Kaggle submission format | Optional |

The test split has **no labels**, so it can never be used to measure accuracy. All evaluation
uses a time-ordered holdout carved from the labelled training file
(see [methodology.md](methodology.md)).

## How to obtain it

1. Sign in to Kaggle and open the competition **"IEEE-CIS Fraud Detection"**
   (`https://www.kaggle.com/competitions/ieee-fraud-detection`).
2. Read the competition rules and click **Join Competition / I Understand and Accept**. The
   download is refused until you have accepted the rules. Check that your intended use is permitted.
3. Download the data, using either method:
   - **Browser:** *Data* tab → *Download All*, then unzip.
   - **Kaggle CLI:**
     ```bash
     pip install kaggle
     # API token: Kaggle → Settings → API → Create New Token → saves kaggle.json
     mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
     kaggle competitions download -c ieee-fraud-detection -p data/raw
     unzip data/raw/ieee-fraud-detection.zip -d data/raw && rm data/raw/ieee-fraud-detection.zip
     ```
4. Verify:
   ```bash
   python -m fraud_detection.data.acquisition
   ```
   It checks that each file is present and that its header matches the expected columns.
   It exits non-zero and lists the problems when something is missing or malformed.

`data/raw/` is git-ignored, and `kaggle.json` must never be committed.

## File fingerprints

SHA-256 of the files this project was built and evaluated on (verified unchanged at the end of
every phase):

| File | SHA-256 |
|---|---|
| `train_transaction.csv` | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
| `train_identity.csv` | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` |
| `test_transaction.csv` | `2a8e51f1d335a86025d2b7f45beb9b78d0ab1edd726ef531d8b71a8a0065c011` |
| `test_identity.csv` | `3e5978cb13ca5e72f52babc4349ae0125e14b87ca8bfabe952ab67bb4ff1e10b` |
| `sample_submission.csv` | `50d7e0d6fcfc6e498efc297001f252101512ccdcb34aefbde6db98f8242a3626` |

```bash
shasum -a 256 data/raw/*.csv
```

## Setup-required behaviour

Until the required files pass the check:

- `python -m fraud_detection.data.acquisition` reports `SETUP REQUIRED`.
- The API's `GET /status` returns `data.state = "setup_required"` and has no scoring endpoint.
- The console's Model Operations page reports the raw data as missing; pages that need scored
  transactions explain what is missing instead of showing charts.
- Integration tests in `tests/integration/` are skipped and say why.

## Known properties to account for

These come from the data provider's published description. They're stated here so that
Phase 2 can verify them, not assumed:

- `TransactionDT` is a time delta in seconds from an **undisclosed** reference datetime. The
  config uses `2017-12-01` only as a community convention for readable calendar features.
  It is labelled as an assumption wherever it is used.
- The test period follows the training period in time. `check_temporal_order` verifies this.
- Identity rows exist for only part of the transactions, so the join is a left join and the
  indicator is kept as `has_identity`.
- Labels come from reported chargebacks, propagated to linked transactions (see
  [data_dictionary.md](data_dictionary.md#label-definition)). They are delayed and noisy.
