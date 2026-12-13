# Reports

This folder holds the outputs that FraudLens generates from the IEEE-CIS Fraud Detection
competition data: exploratory tables and figures, model evaluation results, SHAP explanation
outputs, monitoring results and the written reports built from them.

**None of these generated reports or data-dependent artefacts are included in this public
repository.**

- The raw competition data is not redistributed here.
- Outputs computed from it (tables, figures, metrics, explanation and monitoring results, and
  dashboard screenshots) are retained locally until the applicable competition terms are
  clarified.
- The source code and scripts that produce every output are in this repository, so anyone with
  legitimate access to the data can regenerate them.

| Output | Produced by |
|---|---|
| `eda/`, `figures/eda_*.png`, `data_quality_report.md` | `python -m fraud_detection.analysis.run_eda` |
| `model/`, `figures/model_*.png`, `model_report.md` | `python -m fraud_detection.models.experiment` |
| `explainability/`, `figures/shap_*.png`, `explainability_report.md` | `python -m fraud_detection.explainability.run_explain` |
| `monitoring/` | `python -m fraud_detection.monitoring.run_monitoring` |

Data access and setup: [docs/dataset.md](../docs/dataset.md). Command order:
[docs/execution.md](../docs/execution.md).
