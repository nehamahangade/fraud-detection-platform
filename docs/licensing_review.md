# Licensing review

Status: **the original code is released under the MIT License** ([LICENSE](../LICENSE)). The
competition rules require publicly shared competition code to be under an OSI-approved licence
that does not limit commercial use, and MIT meets that requirement.

## What is original work

Written for this project and owned by its author:
- the Python packages in `src/fraud_detection/`, `api/` and `dashboard/`;
- the tests and the synthetic test data generator (`tests/synthetic.py`);
- `database/schema.sql`, `configs/config.yaml`, the Dockerfile, `docker-compose.yml` and the
  environment template;
- the documentation and the two SVG logos in `dashboard/assets/`.

No third-party source code is copied into the repository.

## What is third-party

| Material | Where | Can the author relicense it? |
|---|---|---|
| IEEE-CIS competition data | Not in the repository | **No.** It belongs to its providers and is governed by the competition rules. |
| Column names and the provider's description of the fields | Code and docs | **No.** They describe the provider's dataset; the code needs them to read the files. |
| Python dependencies | Listed in `requirements.txt`; installed, not distributed | **No.** Each keeps its own licence. |
| Docker base image (`python:3.11-slim`) | Referenced in the Dockerfile | **No.** Pulled at build time; not distributed here. |
| System fonts named in the dashboard CSS | Referenced by name only | **No.** Not distributed. |

## Dependency licences

Read from the installed package metadata:

| Licence | Packages |
|---|---|
| MIT | PyYAML, tabulate, SQLAlchemy, imbalanced-learn, SHAP, Plotly, FastAPI, Pydantic, pydantic-settings, pytest, pytest-cov, Ruff |
| BSD-3-Clause / BSD | pandas, NumPy (with bundled MIT, Zlib, 0BSD, CC0 parts), python-dotenv, scikit-learn, seaborn, uvicorn, httpx, JupyterLab, ipykernel |
| Apache-2.0 | PyArrow, XGBoost, MLflow, Streamlit |
| MIT or Apache-2.0 | structlog |
| PSF-based | Matplotlib |
| LGPL (with exceptions) | psycopg2-binary |

All of these are permissive except psycopg2's LGPL. The project imports psycopg2 as a library
and does not modify or redistribute it, which LGPL allows. None of them prevents licensing the
original code under a permissive licence such as MIT or Apache-2.0.

## Competition-specific conditions

Section 8B of the competition rules, read on 12 December 2026
([kaggle_data_and_code_compliance.md](kaggle_data_and_code_compliance.md)), permits public
sharing of competition code and deems shared code licensed under an Open Source
Initiative-approved licence that does not limit commercial use. It also asks that shared code be
posted on the competition's Kaggle forum or notebooks, which the owner does from their own account.

## Decision

- **MIT** for the original code: OSI-approved, allows commercial use as 8B requires, compatible
  with every dependency above, and widely recognised.
- The licence covers the original code and documentation only. It does not cover the competition
  data, anything derived from it, the dependencies or the provider's field descriptions.
