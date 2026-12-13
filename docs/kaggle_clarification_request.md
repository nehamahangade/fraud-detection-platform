# Clarification request: IEEE-CIS Fraud Detection

Optional draft for the project owner to send to Kaggle from their own account. It has not been
sent. The rules (read on 12 December 2026) already permit publishing the code without the data;
this request only matters if the owner later wants to publish data-derived outputs such as
metrics, findings or figures, which the rules do not expressly address.

---

**Subject:** Sharing a non-commercial portfolio project built on the IEEE-CIS Fraud Detection data

Hello,

I accepted the rules of the IEEE-CIS Fraud Detection competition and used the competition data
after the competition ended to build a non-commercial portfolio project: a fraud detection
pipeline with a scoring API, model explanations, monitoring and an investigation dashboard.

I would like to publish the project on GitHub for my portfolio. The repository would **not**
contain the competition data or any row-level copy of it; users would download the data from
Kaggle themselves after accepting the rules. Before publishing, I would like to confirm what is
permitted.

1. **Section 7B and derived outputs.** Does section 7B cover outputs derived from the data, such
   as transformed tables or aggregate statistics, or only the Competition Data itself?
2. **Aggregate evaluation metrics.** May I publish aggregate results measured on a holdout taken
   from the training file: PR-AUC, ROC-AUC, precision, recall and alert rate?
3. **Aggregate findings and visualisations.** May I publish aggregate exploratory findings (for
   example fraud rate by product or over time), charts of these distributions, and global SHAP
   feature-importance plots?
4. **Anonymised case explanations and screenshots.** May I publish SHAP explanations of
   individual transactions, and screenshots of the dashboard, with transaction identifiers,
   amounts and times masked?
5. **Trained models.** May I distribute model files trained on the competition data?
6. **Section 8B and GitHub.** Does section 8B apply to publishing code on GitHub after the
   competition has ended? If it does, what are the conditions: must the code also be shared on
   Kaggle, and is a particular licence required?
7. **Original code.** May I publish my own original source code under a licence of my choice
   (for example MIT), given that it contains no competition data?

Thank you for your help.

---

Record the reply, with its date, in [kaggle_data_and_code_compliance.md](kaggle_data_and_code_compliance.md).
