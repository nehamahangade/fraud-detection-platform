"""FraudLens API: scoring and status service.

Scores come only from the persisted, evaluated model (models/<version>/). Without a model, or
without the transaction store that history features need, scoring returns 503 and says why.
No score is ever fabricated or computed from incomplete history.

Run:  uvicorn api.main:app --reload
Docs: http://localhost:8000/docs (OpenAPI), docs/api.md
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from fraud_detection import __version__
from fraud_detection.config import ReadOnlyModeError, get_settings
from fraud_detection.data.acquisition import check_raw_data
from fraud_detection.logging_utils import get_logger
from fraud_detection.models.registry import ModelBundle, ModelNotAvailableError, list_versions, load_bundle
from fraud_detection.serving.schemas import (
    BatchRequest,
    BatchResponse,
    ComponentStatus,
    ModelInfo,
    ReasonCode,
    ScoreResponse,
    StatusResponse,
    TransactionIn,
)
from fraud_detection.serving.scorer import InputTypeError, Scorer, band_definitions
from fraud_detection.serving.store import TransactionStore

log = get_logger(__name__)

app = FastAPI(
    title="FraudLens API",
    version=__version__,
    description=(
        "Fraud Investigation & Risk Intelligence: transaction risk scoring with reason codes. "
        "Scores prioritise human review; they are not automated decisions."
    ),
)


# ------------------------------------------------------------------------ runtime


@dataclass
class Runtime:
    bundle: ModelBundle | None = None
    store: TransactionStore | None = None
    scorer: Scorer | None = None
    model_error: str | None = None
    store_error: str | None = None


_lock = threading.Lock()
_runtime: Runtime | None = None


def _database_configured() -> bool:
    s = get_settings()
    return bool(s.fraudlens_database_url or s.postgres_password)


def build_runtime() -> Runtime:
    rt = Runtime()
    try:
        rt.bundle = load_bundle()
    except ModelNotAvailableError as e:
        rt.model_error = str(e)
    except Exception as e:  # corrupt artifact etc.: report the type, never a traceback
        rt.model_error = f"model failed to load ({type(e).__name__})"
        log.error("model_load_failed", error=type(e).__name__)
    if not _database_configured():
        rt.store_error = "no database configured (set POSTGRES_PASSWORD or FRAUDLENS_DATABASE_URL)"
    else:
        try:
            url = get_settings().database_url
            store = TransactionStore.from_url(url)  # read-only engine in demo mode
            if url.startswith("sqlite") and not get_settings().read_only:
                store.create_schema()
            store.ping()
            rt.store = store
        except Exception as e:  # message deliberately omits the URL and credentials
            rt.store_error = f"database unreachable ({type(e).__name__})"
            log.error("store_unavailable", error=type(e).__name__)
    if rt.bundle is not None and rt.store is not None:
        try:
            rt.scorer = Scorer(rt.bundle, rt.store)
            if get_settings().read_only:
                return rt  # demo: the shared store is never written, not even the model registry
            rt.store.register_model(
                rt.bundle.version,
                rt.bundle.config.family,
                rt.bundle.threshold,
                rt.bundle.metadata.get("holdout", {}),
                notes="metrics measured on the temporal holdout window",
            )
        except SQLAlchemyError as e:
            rt.store_error = f"could not register model version ({type(e).__name__})"
            rt.scorer = None
        except Exception as e:
            rt.model_error = f"scorer could not be initialised ({type(e).__name__})"
            rt.scorer = None
    return rt


def get_runtime() -> Runtime:
    global _runtime
    with _lock:
        if _runtime is None:
            _runtime = build_runtime()
        return _runtime


def reset_runtime() -> None:
    """Drop the cached model/store (used by tests and after deploying a new model)."""
    global _runtime
    with _lock:
        _runtime = None


def _require_scorer(rt: Runtime) -> Scorer:
    if rt.bundle is None:
        raise HTTPException(503, detail=f"No trained model is loaded: {rt.model_error}")
    if rt.scorer is None:
        raise HTTPException(
            503,
            detail=f"Scoring unavailable: {rt.store_error or rt.model_error}. History features need the "
            "transaction store, so no score is returned.",
        )
    return rt.scorer


# ---------------------------------------------------------------------- endpoints


@app.exception_handler(ReadOnlyModeError)
def _read_only(_, exc: ReadOnlyModeError) -> JSONResponse:
    """Any write that reaches the store in demo mode is refused, never half-applied."""
    return JSONResponse(status_code=403, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness: the process is up. Says nothing about data or model readiness."""
    return {"status": "ok"}


def _model_status() -> ComponentStatus:
    versions = list_versions(get_settings().models_dir)
    if not versions:
        return ComponentStatus(
            state="not_trained", detail="No persisted model in models/. Scoring is unavailable."
        )
    return ComponentStatus(state="available", detail=f"Latest version: {versions[-1].name}.")


@app.get("/status", response_model=StatusResponse)
def status() -> StatusResponse:
    data = check_raw_data(get_settings().raw_dir)
    missing = [f.filename for f in data.files if f.required_for_training and not f.header_ok]
    data_detail = (
        "Required IEEE-CIS training files present."
        if data.ready_for_training
        else f"Missing or invalid: {', '.join(missing)}. See docs/dataset.md."
    )
    rt = _runtime
    if rt is None:
        db = ComponentStatus(state="not_checked", detail="Checked on the first /model or scoring request.")
    elif rt.store is not None:
        db = ComponentStatus(state="connected", detail="Transaction store reachable.")
    else:
        db = ComponentStatus(state="unavailable", detail=rt.store_error or "unknown")
    return StatusResponse(
        service="fraudlens-api",
        version=__version__,
        mode=get_settings().fraudlens_mode,
        data=ComponentStatus(state=data.state, detail=data_detail),
        model=_model_status(),
        database=db,
    )


@app.get("/model", response_model=ModelInfo)
def model_info(rt: Runtime = Depends(get_runtime)) -> ModelInfo:
    if rt.bundle is None:
        raise HTTPException(503, detail=f"No trained model is loaded: {rt.model_error}")
    m = rt.bundle.metadata
    ho = m.get("holdout", {})
    keep = ("pr_auc", "pr_auc_ci95", "roc_auc", "base_rate", "n", "at_threshold")
    return ModelInfo(
        model_version=rt.bundle.version,
        family=m["model"]["family"],
        strategy=m["model"]["strategy"],
        n_features=len(rt.bundle.feature_names),
        calibration=m.get("calibration", "none"),
        threshold=rt.bundle.threshold,
        threshold_policy="min hypothetical cost on the validation window (assumed costs; see model card)",
        risk_bands=band_definitions(rt.bundle.threshold),
        training_window=m["data"]["windows"]["train"],
        holdout_metrics={k: ho[k] for k in keep if k in ho},
        intended_use=m.get("intended_use", ""),
    )


def _score_one(rt: Runtime, txn: TransactionIn, persist: bool) -> ScoreResponse:
    scorer = _require_scorer(rt)
    row = txn.to_row()
    persist = persist and not get_settings().read_only  # demo mode ignores persist=true
    try:
        s = scorer.score(row)
        persisted = False
        if persist:
            rt.store.record_scored(
                row, rt.bundle.version, s.probability, s.band, s.flagged, s.reasons, source="api"
            )
            persisted = True
    except InputTypeError as e:
        raise HTTPException(422, detail=str(e)) from e
    except SQLAlchemyError as e:
        log.error("store_error", error=type(e).__name__, transaction_id=txn.TransactionID)
        raise HTTPException(
            503, detail="Transaction store error; the score was not produced or saved."
        ) from e
    return ScoreResponse(
        transaction_id=s.transaction_id,
        model_version=rt.bundle.version,
        fraud_probability=s.probability,
        risk_band=s.band,
        is_flagged=s.flagged,
        threshold=rt.bundle.threshold,
        reasons=[ReasonCode(**c) for c in s.reasons],
        other_inputs_log_odds=s.other_inputs_log_odds,
        base_log_odds=s.base_log_odds,
        model_log_odds=s.model_log_odds,
        history_rows_used=s.history_rows,
        persisted=persisted,
        scored_at=datetime.now(UTC),
    )


@app.post("/score", response_model=ScoreResponse)
def score(
    txn: TransactionIn,
    persist: bool = Query(
        True, description="Store the transaction and its prediction. Ignored (never stored) in demo mode."
    ),
    rt: Runtime = Depends(get_runtime),
) -> ScoreResponse:
    """Score one transaction with the persisted model and return reason codes."""
    return _score_one(rt, txn, persist)


@app.post("/score/batch", response_model=BatchResponse)
def score_batch(
    req: BatchRequest,
    persist: bool = Query(True, description="Store each transaction and prediction. Ignored in demo mode."),
    rt: Runtime = Depends(get_runtime),
) -> BatchResponse:
    """Score up to 500 transactions in time order (with ``persist``, an earlier one in the batch
    becomes history for a later one). Results keep the request order."""
    _require_scorer(rt)
    order = sorted(
        range(len(req.transactions)),
        key=lambda i: (req.transactions[i].TransactionDT, req.transactions[i].TransactionID),
    )
    results: dict[int, ScoreResponse] = {}
    for i in order:
        results[i] = _score_one(rt, req.transactions[i], persist)
    return BatchResponse(results=[results[i] for i in range(len(req.transactions))])


@app.get("/predictions/{transaction_id}")
def get_prediction(transaction_id: int, rt: Runtime = Depends(get_runtime)) -> dict:
    """The stored prediction for a transaction under the loaded model version."""
    _require_scorer(rt)
    rec = rt.store.get_prediction(transaction_id, rt.bundle.version)
    if rec is None:
        raise HTTPException(404, detail="No stored prediction for this transaction and model version.")
    return rec
