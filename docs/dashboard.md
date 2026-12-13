# Dashboard guide: FraudLens | Fraud Investigation & Risk Intelligence

A six-page Streamlit console over the real IEEE-CIS data, the persisted model, the transaction
store, and the saved evaluation, explanation and monitoring outputs. Nothing on it is simulated:
every score comes from the persisted model (stored batch score, or re-scored live), and every
chart is computed from stored data or saved reports.


## Starting it

Prerequisites: a persisted model in `models/`, the store seeded and batch-scored
(see [monitoring.md](monitoring.md#running-it)).

```bash
export FRAUDLENS_DATABASE_URL=sqlite:///data/processed/fraudlens.db   # or POSTGRES_* for PostgreSQL
uvicorn api.main:app --port 8000          # optional: explanations then come from the API
streamlit run dashboard/app.py            # http://localhost:8501
```

A relative SQLite path is resolved against the project root, so the console finds the store
from any working directory. Without the API, explanations are computed in-process with the
same `Scorer`, and the page says so ("Re-scored now via in-process scorer"). Without the store,
each page explains what is missing instead of showing empty charts.

## Layout and controls

The sidebar holds only the brand and the six pages, numbered 01–06. Service health (model,
database, scoring API, monitoring) is shown on **Model Operations**, where *Re-check services*
re-reads it.
The current page is marked by a teal rule and number. The `«` button at the top of the
sidebar collapses it; the content then uses the full window width, and the `»` button at the
top left brings the sidebar back.

Each page opens with its index (`03 / 06`), title and a one-line purpose. Where the page uses
it, the **Population** control sits on its own row directly under that line.

### Visual language

The interface uses graphite surfaces and a small, fixed set of colours, each with one job:

| Colour | Meaning |
|---|---|
| Teal | Neutral analysis: the active page, primary actions, the first chart series, scores that lower the estimate |
| Warm amber | Warnings: drift warnings, cases under review |
| Coral / red | High risk: high and critical bands, major alerts, scores that raise the estimate |
| Sage green | Healthy service status, resolved cases |

Risk bands always appear as a square swatch plus the band name, so colour is never the only
cue. Model estimates show the number, the band and a scale of the four bands, drawn to scale,
with the transaction marked. Key figures appear as a ruled ledger in a monospaced face,
sections are separated by hairlines rather than boxed cards, and page titles use a serif face.
The fonts come from the operating system: Charter and SF Mono on macOS; Georgia and Consolas
or Menlo elsewhere.

| Control | Where | Effect |
|---|---|---|
| **Population** | Header of Command Center, Explorer and Workbench | *Holdout* (the labelled transactions in days 152–182, never used for training or model choice) or *Kaggle test* (the unlabelled transactions, days 213–395). Those three pages follow it. |
| **Analyst** | Workbench decision form | Name recorded on every case action; remembered for the session. |
| **Search** | Transaction Explorer | Transaction ID search across every scored population. |

Each page shows its main content first; detail and advanced analysis sit in collapsed
sections. Filters, sort orders and selections persist when you move between pages.

**Read-only demo.** With `FRAUDLENS_MODE=demo`, every page shows a *Demo — Read Only* mark.
The Workbench shows cases and their history but cannot record decisions, notes or status
changes, and monitoring cannot be re-run. The store itself is opened read-only. See
[deployment.md](deployment.md).

## Pages

### 1. Command Center
Four figures (transactions scored, fraud detection rate on labelled data, high-risk alerts,
model status), alerts by day (click a bar to open those alerts in the Explorer, filtered to that
day and band), and the latest high and critical scores with *Investigate* / *View details*.
Collapsed: risk band mix, score distribution, and where labelled fraud landed by band.

### 2. Transaction Explorer
Transaction ID search, then three everyday filters (risk band, product, alerts only); device
type, dataset label, day range and amount sit under *More filters*, which shows how many are
active. Sort by risk, time, amount or ID and page through results. Selecting a row (or
searching an ID) opens the detail panel: score and band, key facts, the top four reasons
re-scored live and checked against the stored score, and a link to the Workbench. The full SHAP
waterfall, plain-language summary and every attribute are under *Full explanation* and
*All transaction details*.


### 3. Investigation Workbench
One case at a time. The alert queue (scores at or above the threshold, filtered by case status
and ordered by risk, time or amount) is a collapsible panel; it opens when no case is selected.
For the selected case: the case header (status, decision, score, key facts), the main
contributing factors, the exact SHAP waterfall from the average transaction to this one, the
decision form (status, decision, note, analyst) and the case history. Collapsed: the
plain-language summary, every transaction field, and the ground truth.

Case workflow: **New → Under Review → Escalated → Resolved / False Positive**.
- Open statuses (New, Under Review, Escalated) carry no decision.
- *Resolved* needs a decision: confirmed fraud or inconclusive.
- *False Positive* records the decision *legitimate*.
- Every change, and every note, is appended to `case_events` with the analyst and time.
  Re-opening a case clears its decision and is audited.

The dataset label is shown only in a collapsed *Ground truth (evaluation only)* panel: a
real investigator would not have it.


### 4. Fraud Intelligence
Four figures and four charts on the labelled file: weekly fraud rate, fraud rate by product,
by amount band, and by card type, card network or device type, all with 95% Wilson intervals.
Filters (time windows, product, amount) are collapsed at the top. *More analysis* holds the
any-segment tool (product, card, email domains, device, browser, OS, identity presence, with a
minimum group size and table), hour of day, amount distribution by label, missing-data effects
and the model's indicator families. These are associations in the data, not causes.


### 5. Model Lab
Headline: selected model, holdout PR-AUC (with interval), ROC-AUC, precision and recall at the
locked threshold. Tabs:
- **Performance**: PR and ROC curves, confusion matrix, and a threshold explorer on the
  **validation** window (it does not change the locked threshold); the threshold sweep and the
  validation-vs-holdout table are collapsed.
- **Calibration**: reliability on the holdout and the chosen method.
- **Feature importance & SHAP**: global SHAP importance, beeswarm and dependence plots;
  case studies collapsed.
- **Details**: model details and selection rule, the candidate comparison, robustness
  (stability over time, the 30-day gap experiment, segments, hypothetical cost sensitivity),
  and the model card's limitations.


### 6. Model Operations
Status cards for the scoring API, database, model and monitoring (with *Re-check services*),
a monitoring alert list (drift, unseen categories, labels pending, rejected events), and tabs
for data drift (the most-shifted inputs and a status summary; week-by-week heatmap and full
table collapsed), missing data, score stability (alert rate and band mix per week; score PSI
collapsed), labelled performance with a delayed-label simulator, event processing and data
checks. *System details and monitoring run* at the bottom holds the source data, last batch
run and *Re-run monitoring* (disabled in the demo).

**Event processing** counts events received, processed, rejected and processing failures, the
average processing time and whether replayed scores match the stored batch scores. A rejected
event failed validation and was never scored; a processing failure passed validation but could
not be scored or saved. Each rejected event is listed with a plain reason (invalid event
format, missing or invalid transaction fields, invalid transaction amount, invalid product
category); the stored validator messages are kept under *Technical details*. **Data checks**
reports whether the scored data has the expected columns and types, and which inputs carry
category values never seen in training.




## Reading the numbers

- A **risk score** is the calibrated probability from the model. It is a reason to review, not a
  finding of fraud.
- **Bands:** low < review threshold (chosen on validation, stored with the model) ≤ elevated < 0.5 ≤ high < 0.8 ≤ critical. Colour always comes
  with the band name.
- **Reason codes** are exact TreeSHAP attributions in log-odds; they add up, with "all other
  inputs", to the model output. They describe the model, not the fraudster.
- Product codes, card fields, addresses and most V/C/D/M fields are **masked** by the data
  provider; the console says so where it matters.

## Tests

`tests/integration/test_dashboard.py` renders all six pages in both scopes against a copy of the
store, records a case action through the Workbench form (and checks a refused one writes
nothing), and searches a transaction in the Explorer.
