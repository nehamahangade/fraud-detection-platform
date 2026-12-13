# Feature catalog (generated)

Generated from `fraud_detection.features.definitions` and the fitted `FeatureBuilder` by `python -m fraud_detection.models.experiment`. Every model input matches exactly one spec (enforced by `tests/unit/test_features.py`).

This public copy omits the per-family column counts and the list of columns dropped by the
training-window rules, because both are computed from the competition data. Running the
experiment writes the full catalog to `reports/feature_catalog.md`, which stays local
(`reports/` is git-ignored), so a run cannot overwrite this file.

## Raw features

### Transaction amount  ·  `TransactionAmt`

- **Definition:** Payment amount in USD.
- **Rationale:** Fraud rate varies non-monotonically across amount deciles.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Card fields  ·  `card[1-6]`

- **Definition:** Masked card attributes. card1/2/3/5 are numeric identifiers kept as numbers for trees; card4/card6 (network, type) are coded categories.
- **Rationale:** Fraud rates differ by card type and network.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Address fields  ·  `addr[12]`

- **Definition:** Masked billing region (addr1) and country (addr2).
- **Rationale:** Missing address is concentrated in one product code (ProductCD C).
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Distances  ·  `dist[12]`

- **Definition:** Masked distances between address/location pairs.
- **Rationale:** Provider-supplied risk signal; heavily missing.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Counting features  ·  `C\d+`

- **Definition:** Masked counts (e.g. addresses linked to the card).
- **Rationale:** Strong signal; highly collinear (many pairs |r| >= 0.95) but kept: trees tolerate it and there are only 14.
- **Available at scoring time:** Yes: supplied with the transaction.
- **Leakage assessment:** Low: provider-computed counts. Their exact look-back is undisclosed, so they could include activity the provider observed after the transaction; Phase 2 found no single feature with AUC near 1, which bounds the risk.

### Timedelta features  ·  `D\d+`

- **Definition:** Masked time deltas in days (e.g. days since previous transaction). Raw relative values only.
- **Rationale:** Among the strongest single raw features in the univariate screen.
- **Available at scoring time:** Yes: supplied with the transaction.
- **Leakage assessment:** Low: relative deltas. A few negative values exist in some columns. The absolute anchor day - D1 is NOT a feature (it behaves like a timestamp).

### Match flags  ·  `M[1-9]`

- **Definition:** T/F match checks (M4: M0/M1/M2), coded as categories.
- **Rationale:** Fraud rates differ when M1-M3 are missing and across M4 values.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Vesta features  ·  `V\d+`

- **Definition:** Masked provider-engineered features, after training-window de-duplication.
- **Rationale:** Include some of the strongest single features; many pairs are near-duplicates.
- **Available at scoring time:** Yes: supplied with the transaction.
- **Leakage assessment:** Low, same caveat as C: undisclosed construction; no near-perfect single feature.

### Identity fields  ·  `id_\d\d`

- **Definition:** Masked network/device attributes; numeric ones as numbers, string ones coded.
- **Rationale:** Present only for a minority of rows and never for ProductCD W.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Product / device / email raw categoricals  ·  `ProductCD|DeviceType|DeviceInfo|P_emaildomain|R_emaildomain`

- **Definition:** Coded categories (training-window vocabulary).
- **Rationale:** Fraud rates differ by product code and device type.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

## Row-level features

### Identity available  ·  `has_identity`

- **Definition:** 1 if an identity record exists for the transaction.
- **Rationale:** Fraud rate differs with identity presence, but it is largely a product indicator (W never has identity).
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Log amount  ·  `amt_log1p`

- **Definition:** log(1 + TransactionAmt).
- **Rationale:** Compresses the heavy right tail for the linear model; trees are invariant.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Amount cents  ·  `amt_cents`

- **Definition:** Fractional part of the amount.
- **Rationale:** Price-point patterns (e.g. .95, .00) differ between merchants and fraud.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Amount decimals  ·  `amt_decimals`

- **Definition:** 0 = whole amount, 2 = two decimals, 3 = more than two (e.g. currency conversion).
- **Rationale:** More than two decimals goes with a higher fraud rate, but only in ProductCD C: largely a product proxy.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Relative hour  ·  `rel_hour(_sin|_cos)?`

- **Definition:** (TransactionDT // 3600) mod 24, plus its sine/cosine. Offset to clock time unknown.
- **Rationale:** Fraud rate peaks in the low-volume hours.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: a cyclic position, not an absolute time (cannot extrapolate across the gap).

### Relative weekday  ·  `rel_weekday`

- **Definition:** (TransactionDT // 86400) mod 7.
- **Rationale:** Weak signal, kept for completeness.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: cyclic.

### Email provider / suffix  ·  `[PR]_email_(provider|suffix)`

- **Definition:** Provider family (google, microsoft, yahoo, apple, aol, US ISP, anonymous, other) and the domain suffix (com, com.mx, ...).
- **Rationale:** Groups rare domains of the same provider; risk differs by provider.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Purchaser = recipient email  ·  `email_P_equals_R`

- **Definition:** 1 if purchaser and recipient domains are equal, NaN if either is missing.
- **Rationale:** Gift/third-party purchases differ in risk.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Match-flag counts  ·  `M_n_(true|false|missing)`

- **Definition:** Number of T, F and missing values across the match flags.
- **Rationale:** Summarises 9 flags that are missing together in blocks.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Device / OS / browser family  ·  `(os|browser|device)_family`

- **Definition:** Version-free family parsed from id_30, id_31 and DeviceInfo.
- **Rationale:** Versions churn (browser versions shift strongly between training and the test period); families are stable.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Screen area  ·  `screen_area`

- **Definition:** Width × height parsed from id_33.
- **Rationale:** Collapses hundreds of resolution strings into one magnitude.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

### Missing counts  ·  `miss_n_(V|D|id)`

- **Definition:** Number of missing V, D and identity fields in the row.
- **Rationale:** Missingness is structured and predictive.
- **Available at scoring time:** Yes: computed from the transaction's own fields.
- **Leakage assessment:** None: uses no label and no other transaction.

## History features

### Velocity counts  ·  `hist_(card1|card_addr|card_email|uid)_n_(1h|24h|7d|30d)`

- **Definition:** Number of transactions with the same key strictly earlier in time, within the window. Keys: card1; card1+addr1; card1+P_emaildomain; uid = card1+addr1+(day-D1). NaN when any key component is missing.
- **Rationale:** Bursts of activity on one card/customer are a classic fraud pattern; labels cluster within entities (Phase 2: most rows of an affected entity are fraud).
- **Available at scoring time:** Yes: needs the scorer to keep transaction history per key (no labels).
- **Leakage assessment:** No target leakage (labels unused). No future leakage: same-second and later rows excluded. Truncated for the first 30 days of history (counts start at zero); for the Kaggle test period the 30-day gap means the windows see no gap-period rows.

### Time since previous  ·  `hist_(card1|card_addr|card_email|uid)_secs_since_prev`

- **Definition:** Seconds since the previous strictly-earlier transaction with the same key.
- **Rationale:** Rapid repeat use is a velocity signal.
- **Available at scoring time:** Yes: needs per-key history.
- **Leakage assessment:** None: past only. Across the Kaggle 30-day gap values are inflated (no gap history).

### Amount vs history  ·  `hist_(card1|card_addr|card_email|uid)_amt_ratio_prior_mean`

- **Definition:** Amount divided by the mean amount of all strictly-earlier transactions with the key.
- **Rationale:** Unusual amount for this card/customer.
- **Available at scoring time:** Yes: needs per-key history.
- **Leakage assessment:** None: past only.

## Fitted features

### Frequency encodings  ·  `freq_.+`

- **Definition:** Share of TRAINING-WINDOW rows with this value (0 if unseen in training; NaN if missing).
- **Rationale:** Rare cards, devices and domains carry different risk; avoids one-hot explosion for the many distinct card1 values.
- **Available at scoring time:** Yes: a lookup table saved with the pipeline.
- **Leakage assessment:** None: fitted on training rows only, never on validation/holdout/test.

### Missing-block indicators  ·  `miss_block_\d\d`

- **Definition:** 1 if a block of columns that are missing together (learned on the training window) is missing for this row.
- **Rationale:** The 339 V columns share a small number of missingness patterns; missingness shifts train → test, so the model sees it explicitly.
- **Available at scoring time:** Yes.
- **Leakage assessment:** None: block membership fitted on training rows only.
