# Experiment methodology

This is the protocol every reported number must follow. It was written before any results existed,
so the evaluation design couldn't be tuned to the results. Where Phase 3 implementation
changed a detail, the change is marked **(Phase 3)** with its reason. No change was made after
seeing holdout numbers.

## 1. Data splits — temporal only

- Sort the labelled training file by `TransactionDT`.
- Train / validation / holdout = **70 / 15 / 15 %** in time order (`configs/config.yaml`).
  An optional `gap_days` buffer between windows tests sensitivity to slowly maturing labels.
- **Validation** is used for model selection, early stopping, threshold choice and calibration fitting.
  **Holdout** is touched once per finalised candidate and is the only source of headline metrics.
- The official Kaggle test file is never used. It has no labels, so it can't support evaluation or selection.
- **(Phase 3)** Tuning is a small, pre-declared neighbourhood evaluated on the validation window
  (stage 2 in `models/experiment.py`), not a search over rolling-origin folds. Refitting the
  feature builder and an early-stopped XGBoost per fold for every candidate would cost several
  hours on a laptop. Rolling-origin folds inside the training window are instead used to
  measure the **stability** of the selected configuration (three expanding folds, feature
  builder refit per fold, fixed boosting rounds).
- **(Phase 3) Selection rule**, fixed before any run: highest validation PR-AUC. Any supervised
  candidate whose PR-AUC reaches the leader's bootstrap 95 % lower bound counts as tied, and
  the tie goes to the lowest inference time. The choice is written to `selection.json` before
  the holdout is scored.
- **(Phase 3) Gap experiment.** Kaggle's test file starts 30 days after training ends. The
  holdout is scored three ways to measure that effect:
  (A) baseline;
  (B) history features computed without the ~32-day validation period, simulating a gap;
  (C) the same configuration refit on train+validation, a fresher model.
- Random K-fold is rejected by the config loader. `assert_time_ordered_split` guards every split.
- Supplementary: holdout metrics recomputed on transactions whose card/entity key never appears
  in training. This measures generalisation to new entities, not recall of known ones.
  Phase 2 measured why this matters: with a proxy entity key, far more of the fraud in a *random*
  holdout belongs to entities already labelled fraud in training than in the *temporal* holdout.
- Every evaluation table is also broken down by ProductCD (at least W vs non-W) and
  `has_identity`, because identity availability is determined by product.

## 2. Leakage controls

- `isFraud` and `TransactionID` can never be features (`assert_no_leakage`).
- Every fitted transformation (imputation, encoding, scaling, frequency and aggregate features)
  is fitted on the training window only, inside an sklearn `Pipeline`.
- Target-derived features, if used, are computed out-of-fold in time order and named so the
  guard can see them.
- Aggregates over an entity use only rows **at or before** the current `TransactionDT`.
- Resampling (SMOTE and similar) is applied to training folds only, never to validation or holdout.

## 3. Models compared

| Family | Models | Purpose |
|---|---|---|
| Reference | Base rate (the PR-AUC of a random ranking) | Floor every model must beat **(Phase 3: the amount-only reference was dropped; the full logistic model is the linear floor)** |
| Baseline | Regularised logistic regression | Interpretable linear benchmark |
| Advanced | XGBoost (histogram, native missing handling) | Primary candidate |
| Imbalance | Class weighting / `scale_pos_weight`, random undersampling, SMOTE variants (imbalanced-learn) | Does rebalancing help ranking, or only shift calibration? |
| Anomaly | Isolation Forest, trained without labels | Unsupervised comparison, scored on the same holdout |

## 4. Metrics

- **Primary: PR-AUC (average precision).** With a fraud base rate of a few percent, ROC-AUC
  overstates performance. Both are reported.
- At the chosen threshold: confusion matrix, precision, recall, F1, FPR, FNR, alert rate,
  and missed fraud amount (hypothetical cost model).
- Review-capacity view: the threshold sweep reports the alert rate at every threshold, so
  precision and recall at a fixed review budget can be read off it. **(Phase 3)** This
  replaces a separate precision@k table.
- Uncertainty: stratified bootstrap 95 % intervals (200 resamples) on validation PR-AUC for
  every candidate, and on holdout PR-AUC/ROC-AUC for the selected model and each segment.
- Cost: training time and inference time (ms per 1,000 rows, model only and end-to-end).

## 5. Threshold optimisation and cost

- The threshold is chosen on **validation**, then applied unchanged to holdout.
- Criteria reported side by side: max F1, recall at a precision floor, and minimum expected cost.
- Cost model (`configs/config.yaml`), stated wherever results use it:
  false negative = the transaction amount, false positive = a fixed assumed review/friction cost.
  **These are modelling assumptions, not business figures.** Results include a sensitivity
  sweep over the false-positive cost.

## 6. Calibration

- Reliability diagrams and Brier score on holdout.
- Compare uncalibrated, Platt (sigmoid) and isotonic, fitted on validation only.
- Calibration matters because the console shows probabilities and cost-based thresholds assume them.

## 7. Explainability

- TreeSHAP on the final model: global importance and dependence by feature family, plus
  per-transaction reason codes for investigators.
- Masked features (C, D, V, id) are explained by family. Their semantics are never invented.

## 8. Tracking and reproducibility

- Every run logs to MLflow: params, feature list, validation metrics and the report directory
  as artifacts; the selected run also logs holdout metrics and the persisted model directory.
  **(Phase 3)** A local `file:./mlruns` URI is stored as SQLite (`mlruns/mlflow.db`, artifacts in
  `mlruns/artifacts`), because MLflow 3 no longer accepts new runs in the plain file store.
  The data fingerprint is
  the SHA-256 of each raw file, listed in [dataset.md](dataset.md). Split boundaries are in
  `metadata.json` and `data/processed/split_manifest.parquet`.
- Seeds are fixed from `project.random_seed`.
- The persisted artifact contains the fitted pipeline, threshold, feature list and training
  window, so a reloaded model reproduces its holdout scores exactly. A test enforces this.
- **Serving reproduces evaluation.** Batch scoring recomputes the holdout through the serving
  feature path and refuses to write unless PR-AUC equals the stored value (it does). The API and the event processor return the stored batch score for the
  same transaction to within 0.0 (40 API calls and 300 replayed events checked).
- **Monitoring** (drift, missingness, schema, delayed-label performance) is described in
  [monitoring.md](monitoring.md). It uses the training window as the input reference and the
  validation window as the score reference; it never reads Kaggle test labels (there are none).
