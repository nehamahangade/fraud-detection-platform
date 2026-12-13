# Explainability: how to read FraudLens explanations

Generated results (`reports/explainability_report.md`) are produced locally from the competition
data and are not part of this public repository.
Code: `src/fraud_detection/explainability/`.
Run: `python -m fraud_detection.explainability.run_explain`.
In the console: the Investigation Workbench draws each alert as an exact SHAP waterfall (average
transaction → listed reasons → all other inputs → this transaction); Model Lab → Explainability
shows the global importance, beeswarm, dependence plots and the case studies below.

## For investigators: what a reason code says

Each score comes with a short list like this:

```text
Model risk estimate: <estimate>% (at or above the review threshold of <threshold>%).
Main factors raising the estimate:
  - Earlier transactions on this card in the previous 24 hours: <value> (strong)
  - Device/identity data was supplied: <value> (moderate)
Main factors lowering the estimate:
  - Number of match checks that passed: <value> (slight)
```

(Illustrative format only; real cases are in the generated report.)

- **What it means:** these are the inputs that moved *this* transaction's score most, and in
  which direction, according to the model.
- **What it does not mean:** it isn't evidence that fraud happened, and it isn't the reason
  fraud happened. A factor can raise the score because, in past data, it tended to accompany
  fraud. Many legitimate transactions share it.
- **Strength** describes the size of the push in log-odds: strong ≥ 1.0, moderate ≥ 0.3,
  slight below that. A strong push on a low-base-rate score can still leave the probability
  small.
- **"missing"** is a real value to the model. Identity fields are only collected for some
  products and devices; product W has none at all. "Identity data missing" describes the data
  available, not the customer.
- **Masked fields** (C, D, M, V, id_) are named as masked. Their business meaning was never
  disclosed by the data provider, and FraudLens never guesses it.

## Method

- **TreeSHAP, exact.** Contributions come from XGBoost's native `pred_contribs`, computed on the
  trees the model actually uses (up to its early-stopping iteration). For every explained row
  the code checks that `base + Σ contributions = model margin` and that `sigmoid(margin)`
  equals the model's own `predict_proba`. The `shap` package is used as an independent
  cross-check, and its result is recorded in the report.
- **Same transformations as scoring.** Explanations are computed on the output of the
  persisted `FeatureBuilder`, from holdout rows rebuilt from raw data. The run fails unless the
  rebuilt rows reproduce the stored holdout PR-AUC.
- **Units.** SHAP values are in log-odds of the *uncalibrated* booster. The calibrator is
  monotone, so the direction and ranking of reasons carry over to the displayed probability.
  The size in probability points does not, because it depends on the rest of the row.
- **Sample.** Global plots use a uniform random sample of the holdout window (20,000 rows by
  default, seed 42).
- **Case studies** are chosen by fixed rules, never by hand:
  - (A) the highest-scoring confirmed fraud;
  - (B) the highest-scoring legitimate transaction (worst false alarm);
  - (C) the largest-amount fraud below the threshold (costliest miss);
  - (D) the flagged transaction closest to the threshold.

## Display labels for model inputs

Charts and explanations show readable labels instead of raw column names. The labels are
defined in one place, `src/fraud_detection/explainability/labels.py`, and are for display
only. The model, SHAP values, API requests and responses, stored reason codes and every data
step keep the original names.

| Original name | Display label |
|---|---|
| `TransactionAmt` | Transaction Amount |
| `freq_card1` | Card 1 Transaction Frequency |
| `freq_addr1` | Address Transaction Frequency |
| `hist_card_email_amt_ratio_prior_mean` | Historical Card–Email Amount Ratio |
| `hist_card1_n_24h` | Historical Card Transactions (Previous 24 Hours) |
| `C13` | Anonymized Transaction Signal 13 |
| `D5` | Anonymized Time-Delta Signal 5 |
| `M4` | Anonymized Match Signal 4 |
| `V258` | Anonymized Vesta Signal 258 |
| `id_01` | Anonymized Identity Signal 1 |
| `card1` | Card 1 (Anonymized) |

**Anonymized fields.** The data provider masked the meaning of the C, D, M, V, id and dist
columns, the card codes and the address codes.
- Their labels say "Anonymized" and keep the column number.
- Their notes quote only the provider's published description of the whole group, for
  example "Counts, such as how many addresses are found to be associated with the payment
  card".
- No individual masked column is given a business meaning.
- `id_30`, `id_31` and `id_33` are the exception: their values are readable operating-system,
  browser and screen-size strings (for example "Windows 10", "chrome 63.0", "1920x1080"), so
  their labels name what the values show and still say the field is anonymized.

**Where the original name stays visible:**
- **Reason lists (Explorer and Workbench):** the original name is printed in a monospaced
  face under each reason. Hovering the reason shows the original name and the description.
- **SHAP waterfall, importance chart and drift chart:** hover text shows the original name.
- **Model Lab:** *Technical names* lists the label, the original input and what is known of
  it for every input in the importance chart and the dependence plot.
- **Fraud Intelligence and Model Operations tables:** a *Model input* column.

Merged reasons show one label: the amount and its log are summed into one reason, as are the
hour and its sine and cosine. The original-name line lists every input behind such a reason.

The API's `description` field and the stored `top_reasons` are unchanged. The dashboard builds
its labels from each reason's `feature` field.

## Interpretation cautions

1. **Correlated inputs share credit arbitrarily.** Many V columns are near-copies, even after
   de-duplication at |r| ≥ 0.95. So are the four history keys and the C counts. When two inputs
   carry the same signal, the trees may credit either one. Read importance at **family** level
   (`family_importance.csv`), and treat a single V column's rank as unstable. The report lists
   correlated pairs among the top 20 inputs.
2. **Missingness is a signal, not an error.** The report gives each input's missing rate and
   the share of its attribution that occurs when it is missing. Missing-block indicators
   (`miss_block_NN`) stand for groups of fields that are absent together. They mostly encode
   *which data-collection path* a transaction went through, which overlaps with product and
   device.
3. **Importance is not effect.** Global importance is the average size of an input's push on
   individual scores. Removing an input and retraining could shift its signal to correlated
   inputs with little loss.
4. **Dependence plots show model behaviour.** A rising curve means the model scores higher
   values as riskier. It does not mean raising the value would make a transaction riskier.
5. **Identifiers and frequencies.** `card1`, `addr1` and their frequency encodings let the model
   recognise specific card ranges and regions seen in training. That can be useful, but it ages:
   new card ranges have no learned pattern (see the unseen-customer group in the [model card](model_card.md)).
