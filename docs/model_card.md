# Model card: FraudLens fraud risk model

Model details come from the persisted artifacts (`models/<version>/metadata.json`) and the MLflow
run records. Evaluation results computed from the competition data are kept locally and are not
part of this public repository (see [reports/README.md](../reports/README.md)).

## Model details

| | |
|---|---|
| Version | `fraudlens-xgboost-20261212-060111` |
| MLflow run | Logged to the local MLflow store (`mlruns/mlflow.db`, experiment `fraudlens-phase3`), not included here |
| Type | XGBoost classifier (`hist`, depth 8, learning rate 0.05, 3,000 trees, subsample 0.8, colsample 0.5), class-weighted (`scale_pos_weight` = negatives/positives) |
| Inputs | Features from a fitted `FeatureBuilder`, documented in [feature_catalog.md](feature_catalog.md) |
| Calibration | Platt (sigmoid), fitted on the validation window |
| Decision threshold | Set on the calibrated probability at the minimum *hypothetical* cost on validation ($10 per alert assumed; a missed fraud costs its amount) |
| Risk bands (API) | low < threshold ≤ elevated < 0.5 ≤ high < 0.8 ≤ critical |
| Owner | FraudLens portfolio project |

## Intended use

- Ranking card-not-present transactions by estimated fraud risk, to prioritise **human review**.
- Producing reason codes that help an investigator start a review
  ([explainability.md](explainability.md)).

## Out of scope

- Automatic declines or account actions without human review.
- Any population, merchant base or period other than the IEEE-CIS data without revalidation.
- Credit, identity or eligibility decisions about people.

## Training data

- IEEE-CIS Fraud Detection (Vesta, 2019), labelled file only. See [dataset.md](dataset.md) and
  [data_dictionary.md](data_dictionary.md).
- Training window: days 1–120 of the labelled file (the first 70 % in time order).
- Labels are chargeback-derived, delayed and noisy.

## Evaluation

- **Holdout:** the last 15 % of the labelled file in time order (days 152–182). It is scored
  once per finalised candidate, after selection, threshold and calibration are locked.
- **Metrics:** PR-AUC (headline, with a bootstrap 95 % interval), ROC-AUC, precision, recall,
  F1, false-positive and false-negative rates and alert rate at the threshold, Brier score and
  expected calibration error, and the confusion matrix.
- **Groups:** ProductCD W (no identity data) against other products, and approximate customers
  seen before against those never seen in training.
- **Stability:** three rolling-origin folds inside the training window, and a 30-day gap
  experiment that measures model ageing.

Running `python -m fraud_detection.models.experiment` writes these results to `reports/model/`
and `reports/model_report.md`. They are retained locally and not published here.

## Limitations and risks

- **Weak on product W.** Product W has no identity data, and it is where most of the missed
  fraud is.
- **Weaker on new customers.** Performance drops for customers the model has never seen.
- **Staleness.** Performance decays within a month. Retraining on fresh labels matters more
  than anything tuned here.
- **Tree cap.** The model reached its 3,000-tree cap without early stopping, so it may be
  under-trained.
- **Masked features.** Most inputs are masked provider features (V, C, D, M, id). Their meaning
  is unknown, so explanations of them are limited to "masked feature X".
- **History dependence.** Scores depend on prior transactions on the same card. A scorer without
  that history computes different inputs, so the API refuses to score without its transaction
  store.
- **Drift on later data.** The Kaggle test period has no labels, so only input and score
  drift can be measured there; several inputs and many browser and identity values differ from
  training. See [monitoring.md](monitoring.md).
- **Hypothetical costs.** The threshold rests on assumed costs. Under other assumptions it moves
  a lot.

See also [responsible_use.md](responsible_use.md).
