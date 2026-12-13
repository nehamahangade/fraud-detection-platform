# Kaggle data and code compliance

FraudLens is built on the **IEEE-CIS Fraud Detection** competition data, which Kaggle distributes
under the competition's rules:
<https://www.kaggle.com/competitions/ieee-fraud-detection/rules>.

This document records how the project applies those rules to sharing it publicly. It is a
working record, not legal advice.

## Status of the rule review

The rules page was read in full on **12 December 2026** (rendered in a browser, signed out; the
page shows the complete rules without signing in). The competition ran from 15 July 2019 to
3 October 2019 and now accepts only late submissions. The sections below are summarised in this
project's own words, with short quotations; the page itself is the authoritative text.

| Section | What it says |
|---|---|
| 7 (definition) | *Competition Data* is the data available from the competition website for use in the competition, including any prototype or executable code provided there. |
| 7A Data Access and Use | The data may be used for **non-commercial purposes only**, including taking part in the competition, the Kaggle forums, and "academic research and education". |
| 7B Data Security | Participants must take reasonable measures to keep the data from anyone who has not agreed to the rules, and must not transmit, duplicate, publish or redistribute it to anyone not participating. |
| 7C External Data | Concerns other data used to build submissions; it had to be disclosed on the forum before the entry deadline. Not relevant here: FraudLens uses no external data. |
| 8A Private Code Sharing | Privately sharing *Competition Code* (code developed in connection with or based on the data) is prohibited **during the Competition Period**. |
| 8B Public Code Sharing | Publicly sharing Competition Code **is permitted**, provided it does not violate third-party intellectual property rights. Code that is shared must be shared on Kaggle, in the competition's discussion forum or notebooks, and shared code is deemed licensed under an Open Source Initiative-approved licence that "in no event limits commercial use". |
| 8C Use of Open Source | Open source code used in a submission model must be under an OSI-approved licence that does not limit commercial use. |

The competition-specific terms also set the winner licence type to *Open-Source*; that applies
to prize winners' submissions, not to this project.

## How the rules apply to this repository

- **Use of the data (7A).** FraudLens is a non-commercial portfolio and education project, which
  falls within the permitted use.
- **Redistribution of the data (7B).** The repository contains no Competition Data and no
  row-level copy of it. Users download the data from Kaggle themselves, after accepting the
  rules. The local database, transformed files and other derived outputs stay on the owner's
  machine.
- **Code sharing (8A, 8B).** The code is Competition Code. 8A does not apply, because the
  competition period ended in 2019 and the code is shared publicly, not privately. 8B permits
  public sharing, with two conditions the project meets as follows:
  - *Licence.* The code is released under the MIT License, which is OSI-approved and does not
    limit commercial use (see [licensing_review.md](licensing_review.md)).
  - *Sharing on Kaggle.* 8B asks that shared code also be posted on the competition's Kaggle
    discussion forum or notebooks. The owner should post a link to the repository in the
    competition's discussion forum from their own Kaggle account. This has not been done yet.
- **Third-party rights (8B).** No third-party source code is copied into the repository; all
  dependencies are installed from their own distributions under their own licences.
- **Open source in the model (8C).** All modelling dependencies (XGBoost, scikit-learn,
  imbalanced-learn, SHAP) are under OSI-approved licences that allow commercial use.

## Categories of material

| Material | In the public repository? | Assessment |
|---|---|---|
| Raw Competition Data (`train_*.csv`, `test_*.csv`, `sample_submission.csv`) | No | **Restricted by 7B.** Never redistributed. |
| Transformed data (merged Parquet files, scored tables, split manifest) | No | **Restricted.** Row-level copies of the data in another format. |
| Database contents (`fraudlens.db` and its backups) | No | **Restricted.** It stores transaction rows, scores and case records. |
| Trained model files | No | **Kept local.** The rules do not address models trained on the data; they are left out. |
| Aggregate metrics, EDA findings, charts, SHAP outputs | No | **Kept local.** The rules do not expressly cover outputs derived from the data; they are left out rather than assumed to be permitted. |
| Dashboard screenshots | No | **Excluded by decision.** They show data-derived values. |
| Original source code, tests and documentation | Yes | **Permitted by 8B** as public code sharing, under the MIT License. |
| Column names and the published description of the data | Yes (in code and docs) | Needed for the code to work. They follow Kaggle's public description of the data, not values from the files. |

## Git history

The local development history contains data-derived reports from before the public release was
prepared, so it is not published. The public history was instead organised into stages from the
finished, audited release tree: each commit adds a group of the final files (configuration, data
handling, analysis, features, models, explainability, serving, monitoring, dashboard,
documentation). Commit dates are publication dates, not development dates. Every commit in the
public history was checked for competition data, data-derived outputs and secrets before it was
published.

## Open points

- Post a link to the repository in the competition's Kaggle discussion forum (8B). Only the owner
  can do this, from their own account.
- Whether aggregate metrics, findings or figures may be published is not settled by the rules.
  They stay local unless Kaggle confirms otherwise; the draft in
  [kaggle_clarification_request.md](kaggle_clarification_request.md) asks about them.

Every data-derived output stays local (see [reports/README.md](../reports/README.md)).
