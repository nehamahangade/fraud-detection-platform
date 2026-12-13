"""Console data access: the transaction store, saved reports, the persisted model and the API.

Every number the console shows comes from one of these sources:
    * the transaction store (scored transactions, predictions, cases, event log);
    * saved experiment / explainability / monitoring outputs under reports/;
    * the persisted model, through the scoring API, or in-process through the same Scorer
      class the API uses when the API is not running (the page says which).
Nothing is substituted when a source is missing: the caller gets None and shows why.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st
from sqlalchemy import and_, case, func, literal, or_, select
from sqlalchemy.engine import Engine

from fraud_detection.config import get_settings
from fraud_detection.data import schema
from fraud_detection.explainability.explain import explain_text
from fraud_detection.explainability.labels import reason_label
from fraud_detection.models.registry import ModelBundle, ModelNotAvailableError, list_versions, load_bundle
from fraud_detection.serving.batch import scored_dir
from fraud_detection.serving.cases import DECISION_LABELS, STATUS_LABELS, CaseStore
from fraud_detection.serving.schemas import payload_from_raw
from fraud_detection.serving.scorer import Scorer
from fraud_detection.serving.store import (
    TransactionStore,
    event_log,
    investigation_cases,
    make_engine,
    predictions,
    scoring_runs,
    transactions,
)

DAY = 86_400


def synthetic_demo() -> bool:
    """The hosted demo (dashboard/demo_app.py): every source is synthetic, built by fraud_detection.demo."""
    return os.environ.get("FRAUDLENS_DEMO_DATA") == "synthetic"


SYNTHETIC_NOTICE = "SYNTHETIC DATA · NOT REAL TRANSACTIONS OR IEEE-CIS RESULTS"
_SYNTHETIC_TERMS = (  # longest first; applied only in the synthetic demo
    ("labelled IEEE-CIS data", "labelled data"),
    ("real Kaggle-test transactions", "unlabelled test transactions"),
    ("the Kaggle test file", "the unlabelled test file"),
    ("real later transactions", "later transactions"),
    ("are masked by the data provider", "are anonymised codes"),
    ("the Kaggle test", "the unlabelled test"),
    ("Kaggle test", "Unlabelled test"),
)


def term(text: str) -> str:
    """Dataset wording for the current deployment: the synthetic demo never names the real data.

    The demo states once per page, in the header, that its data is synthetic; other text stays neutral.
    """
    if synthetic_demo():
        for real, synthetic in _SYNTHETIC_TERMS:
            text = text.replace(real, synthetic)
    return text


SCOPES = {
    "holdout": ("Holdout window", "labelled; never used for training or model choice"),
    "test": (term("Kaggle test period"), term("real later transactions; no labels exist")),
    "live": ("API & event intake", "transactions first seen by the API"),
}
LABELLED = {"train", "validation", "holdout"}
CASE_LABEL = STATUS_LABELS
DECISION_LABEL = DECISION_LABELS


# ------------------------------------------------------------------ sources
def settings():
    return get_settings()


def database_configured() -> bool:
    s = settings()
    return bool(s.fraudlens_database_url or s.postgres_password)


def read_only() -> bool:
    """Public demonstration mode (FRAUDLENS_MODE=demo): nothing in the shared store may change."""
    return settings().read_only


@st.cache_resource(show_spinner=False)
def _engine_cached(url: str, read_only: bool = False) -> Engine:
    # in demo mode the database itself refuses writes (SQLite mode=ro / PostgreSQL read-only sessions)
    return TransactionStore(make_engine(url, read_only=read_only)).engine


def engine() -> tuple[Engine | None, str]:
    """(engine, problem). The URL and credentials never appear in the message."""
    if not database_configured():
        return None, "No database configured. Set FRAUDLENS_DATABASE_URL (see docs/dashboard.md)."
    try:
        e = _engine_cached(settings().database_url, read_only())
        with e.connect() as c:
            c.execute(select(1))
        return e, ""
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        return None, f"Database unreachable ({type(exc).__name__})."


@st.cache_resource(show_spinner="Loading the persisted model…")
def _bundle_cached(version_dir: str) -> ModelBundle:
    return load_bundle(Path(version_dir).name)


def bundle() -> tuple[ModelBundle | None, str]:
    versions = list_versions(settings().models_dir)
    if not versions:
        return None, "No trained model was found in the models folder."
    try:
        return _bundle_cached(str(versions[-1])), ""
    except ModelNotAvailableError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001
        return None, f"Model failed to load ({type(exc).__name__})."


@st.cache_resource(show_spinner=False)
def _scorer_cached(version_dir: str, url: str) -> Scorer:
    return Scorer(_bundle_cached(version_dir), TransactionStore(_engine_cached(url, read_only())))


def cases() -> CaseStore | None:
    e, _ = engine()
    return CaseStore(e) if e is not None else None


def model_version() -> str | None:
    b, _ = bundle()
    return b.version if b else None


# -------------------------------------------------------------------- API
@st.cache_data(ttl=15, show_spinner=False)
def api_health() -> dict:
    url = settings().fraudlens_api_url.rstrip("/")
    t0 = time.perf_counter()
    try:
        r = httpx.get(f"{url}/status", timeout=1.5)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            return {
                "state": "error",
                "detail": f"the scoring API answered with an error (HTTP {r.status_code})",
                "ms": ms,
            }
        return {"state": "up", "detail": "API reachable", "ms": ms, "status": r.json()}
    except httpx.HTTPError as exc:
        return {
            "state": "down",
            "detail": "no response from the scoring API address",
            "error": type(exc).__name__,
            "ms": None,
        }


# ---------------------------------------------------------------- filters
@dataclass(frozen=True)
class Filters:
    scope: str = "holdout"
    bands: tuple[str, ...] = ()
    flagged_only: bool = False
    amount_min: float | None = None
    amount_max: float | None = None
    products: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()
    day_min: int | None = None
    day_max: int | None = None
    label: str = "any"  # any / fraud / legit (dataset label; labelled windows only)
    case_status: tuple[str, ...] = ()
    transaction_id: int | None = None
    extra: dict = field(default_factory=dict, compare=False, hash=False)


def _where(f: Filters, version: str) -> list:
    t, p, c = transactions, predictions, investigation_cases
    cond = [p.c.model_version == version]
    if f.transaction_id is not None:
        return [*cond, t.c.transaction_id == int(f.transaction_id)]
    cond.append(t.c.split == f.scope)
    if f.bands:
        cond.append(p.c.risk_band.in_(f.bands))
    if f.flagged_only:
        cond.append(p.c.is_flagged.is_(True))
    if f.amount_min is not None:
        cond.append(t.c.amount >= f.amount_min)
    if f.amount_max is not None:
        cond.append(t.c.amount <= f.amount_max)
    if f.products:
        cond.append(t.c.product_cd.in_(f.products))
    if f.devices:
        devs = [d for d in f.devices if d != "unknown"]
        parts = [t.c.device_type.in_(devs)] if devs else []
        if "unknown" in f.devices:
            parts.append(t.c.device_type.is_(None))
        cond.append(or_(*parts))
    if f.day_min is not None:
        cond.append(t.c.transaction_dt >= f.day_min * DAY)
    if f.day_max is not None:
        cond.append(t.c.transaction_dt < (f.day_max + 1) * DAY)
    if f.label == "fraud":
        cond.append(t.c.is_fraud == 1)
    elif f.label == "legit":
        cond.append(t.c.is_fraud == 0)
    if f.case_status:
        parts = [c.c.status.in_(f.case_status)]
        if "new" in f.case_status:
            parts.append(c.c.status.is_(None))
        cond.append(or_(*parts))
    return cond


def _joined():
    t, p, c = transactions, predictions, investigation_cases
    return t.join(p, p.c.transaction_id == t.c.transaction_id).outerjoin(
        c, c.c.transaction_id == t.c.transaction_id
    )


SORTS = {
    "Risk score": predictions.c.fraud_probability,
    "Amount": transactions.c.amount,
    "Time": transactions.c.transaction_dt,
    "Transaction ID": transactions.c.transaction_id,
}
COLUMNS = [
    transactions.c.transaction_id,
    transactions.c.split,
    transactions.c.transaction_dt,
    transactions.c.amount,
    transactions.c.product_cd,
    transactions.c.card4,
    transactions.c.card6,
    transactions.c.p_emaildomain,
    transactions.c.device_type,
    transactions.c.has_identity,
    predictions.c.fraud_probability,
    predictions.c.risk_band,
    predictions.c.is_flagged,
    predictions.c.source,
    transactions.c.is_fraud,
    investigation_cases.c.status.label("case_status"),
    investigation_cases.c.analyst_decision,
]


@st.cache_data(ttl=30, show_spinner=False)
def query_transactions(
    f: Filters, sort: str, descending: bool, page: int, page_size: int, version: str
) -> tuple[pd.DataFrame, int]:
    e, _ = engine()
    if e is None:
        return pd.DataFrame(), 0
    where = and_(*_where(f, version))
    order = SORTS[sort].desc() if descending else SORTS[sort].asc()
    q = (
        select(*COLUMNS)
        .select_from(_joined())
        .where(where)
        .order_by(order, transactions.c.transaction_id)
        .limit(page_size)
        .offset(page * page_size)
    )
    n = select(func.count()).select_from(_joined()).where(where)
    with e.connect() as c:
        rows = c.execute(q).fetchall()
        total = int(c.execute(n).scalar_one())
    df = pd.DataFrame(rows, columns=[col.name for col in COLUMNS])
    if len(df):
        df["amount"] = df["amount"].astype(float)
    return df, total


@st.cache_data(ttl=30, show_spinner=False)
def daily_summary(scope: str, version: str) -> pd.DataFrame:
    """Per day and risk band: count, labelled frauds, amount."""
    e, _ = engine()
    if e is None:
        return pd.DataFrame()
    t, p = transactions, predictions
    day = t.c.transaction_dt // DAY  # floor division, rendered per dialect
    q = (
        select(
            day.label("day"),
            p.c.risk_band,
            func.count().label("n"),
            func.sum(t.c.is_fraud).label("fraud"),
            func.count(t.c.is_fraud).label("labelled"),
            func.sum(t.c.amount).label("amount"),
        )
        .select_from(t.join(p, p.c.transaction_id == t.c.transaction_id))
        .where(and_(t.c.split == scope, p.c.model_version == version))
        .group_by(day, p.c.risk_band)
    )
    with e.connect() as c:
        df = pd.DataFrame(
            c.execute(q).fetchall(), columns=["day", "band", "n", "fraud", "labelled", "amount"]
        )
    if len(df):
        df["day"] = df["day"].astype(int)
        df["amount"] = df["amount"].astype(float)
        df["fraud"] = pd.to_numeric(df["fraud"]).fillna(0)
    return df


@st.cache_data(ttl=30, show_spinner=False)
def scope_counts(version: str) -> dict[str, int]:
    e, _ = engine()
    if e is None:
        return {}
    q = (
        select(transactions.c.split, func.count())
        .select_from(
            transactions.join(predictions, predictions.c.transaction_id == transactions.c.transaction_id)
        )
        .where(predictions.c.model_version == version)
        .group_by(transactions.c.split)
    )
    with e.connect() as c:
        return {s: int(n) for s, n in c.execute(q).fetchall()}


@st.cache_data(ttl=30, show_spinner=False)
def scope_facets(scope: str, version: str) -> dict:
    """Value ranges for filter widgets (from the store, not assumed)."""
    e, _ = engine()
    if e is None:
        return {}
    t, p = transactions, predictions
    base = t.join(p, p.c.transaction_id == t.c.transaction_id)
    cond = and_(t.c.split == scope, p.c.model_version == version)
    with e.connect() as c:
        r = c.execute(
            select(func.min(t.c.transaction_dt), func.max(t.c.transaction_dt), func.max(t.c.amount))
            .select_from(base)
            .where(cond)
        ).first()
        prods = [
            x for (x,) in c.execute(select(t.c.product_cd).select_from(base).where(cond).distinct()) if x
        ]
    if r is None or r[0] is None:
        return {}
    return {
        "day_min": int(r[0] // DAY),
        "day_max": int(r[1] // DAY),
        "amount_max": float(r[2]),
        "products": sorted(prods),
    }


@st.cache_data(ttl=10, show_spinner=False)
def case_queue_counts(scope: str, version: str) -> dict[str, int]:
    """Flagged transactions in scope by case status (no case row = new)."""
    e, _ = engine()
    if e is None:
        return {}
    t, p, c = transactions, predictions, investigation_cases
    status = func.coalesce(c.c.status, literal("new"))
    q = (
        select(status, func.count())
        .select_from(_joined())
        .where(and_(t.c.split == scope, p.c.model_version == version, p.c.is_flagged.is_(True)))
        .group_by(status)
    )
    with e.connect() as conn:
        return {s: int(n) for s, n in conn.execute(q).fetchall()}


@st.cache_data(ttl=10, show_spinner=False)
def all_case_counts() -> pd.DataFrame:
    e, _ = engine()
    if e is None:
        return pd.DataFrame()
    c, t = investigation_cases, transactions
    q = (
        select(c.c.status, c.c.analyst_decision, t.c.split, func.count().label("n"))
        .select_from(c.join(t, t.c.transaction_id == c.c.transaction_id))
        .group_by(c.c.status, c.c.analyst_decision, t.c.split)
    )
    with e.connect() as conn:
        return pd.DataFrame(conn.execute(q).fetchall(), columns=["status", "decision", "split", "n"])


@st.cache_data(ttl=10, show_spinner=False)
def transaction_record(tid: int, version: str) -> dict | None:
    e, _ = engine()
    if e is None:
        return None
    q = (
        select(*COLUMNS, investigation_cases.c.updated_at, investigation_cases.c.assignee)
        .select_from(_joined())
        .where(and_(transactions.c.transaction_id == int(tid), predictions.c.model_version == version))
    )
    with e.connect() as c:
        r = c.execute(q).first()
    return dict(r._mapping) if r else None


@st.cache_data(ttl=60, show_spinner=False)
def scoring_run_log() -> pd.DataFrame:
    e, _ = engine()
    if e is None:
        return pd.DataFrame()
    with e.connect() as c:
        rows = c.execute(select(scoring_runs).order_by(scoring_runs.c.run_id.desc()).limit(20)).fetchall()
    return pd.DataFrame(rows, columns=[col.name for col in scoring_runs.columns])


@st.cache_data(ttl=10, show_spinner=False)
def event_runs() -> pd.DataFrame:
    """Per event-processing run: counts by outcome, latency and agreement with batch scores."""
    e, _ = engine()
    if e is None:
        return pd.DataFrame()
    el = event_log
    q = (
        select(
            el.c.run_id,
            func.min(el.c.received_at).label("started"),
            func.max(el.c.received_at).label("finished"),
            func.count().label("events"),
            func.sum(case((el.c.status == "scored", 1), else_=0)).label("scored"),
            func.sum(case((el.c.status == "rejected", 1), else_=0)).label("rejected"),
            func.sum(case((el.c.status == "failed", 1), else_=0)).label("failed"),
            func.avg(el.c.latency_ms).label("mean_latency_ms"),
            func.max(func.abs(el.c.fraud_probability - el.c.batch_probability)).label("max_diff_vs_batch"),
            func.count(el.c.batch_probability).label("compared"),
        )
        .group_by(el.c.run_id)
        .order_by(func.min(el.c.received_at).desc())
    )
    with e.connect() as c:
        return pd.DataFrame(c.execute(q).fetchall(), columns=list(q.selected_columns.keys()))


@st.cache_data(ttl=10, show_spinner=False)
def event_rows(run_id: str) -> pd.DataFrame:
    e, _ = engine()
    if e is None:
        return pd.DataFrame()
    q = select(event_log).where(event_log.c.run_id == run_id).order_by(event_log.c.seq)
    with e.connect() as c:
        return pd.DataFrame(c.execute(q).fetchall(), columns=[col.name for col in event_log.columns])


# ------------------------------------------------------------- reports
def reports_dir() -> Path:
    return settings().reports_dir


@st.cache_data(ttl=300, show_spinner=False)
def report_csv(rel: str) -> pd.DataFrame | None:
    p = reports_dir() / rel
    return pd.read_csv(p) if p.is_file() else None


@st.cache_data(ttl=300, show_spinner=False)
def report_json(rel: str) -> dict | None:
    p = reports_dir() / rel
    return json.loads(p.read_text()) if p.is_file() else None


def report_mtime(rel: str) -> float | None:
    p = reports_dir() / rel
    return p.stat().st_mtime if p.exists() else None


def figure_path(name: str) -> Path | None:
    p = reports_dir() / "figures" / name
    return p if p.is_file() else None


@st.cache_data(ttl=600, show_spinner="Reading scored window…")
def snapshot(window: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame | None:
    p = scored_dir(settings()) / f"{window}.parquet"
    if not p.is_file():
        return None
    return pd.read_parquet(p, columns=list(columns) if columns else None)


# ------------------------------------------------- one transaction in full
@st.cache_data(ttl=600, show_spinner=False)
def raw_row(tid: int, split: str) -> dict | None:
    """All contract columns of one transaction (from the batch lookup file of its window)."""
    p = scored_dir(settings()) / f"{split}_raw.parquet"
    if not p.is_file():
        return None
    df = pd.read_parquet(p, filters=[(schema.ID_COL, "==", int(tid))])
    return df.iloc[0].to_dict() if len(df) else None


@st.cache_data(ttl=600, show_spinner="Scoring with the persisted model…")
def explain(tid: int, split: str) -> dict:
    """Score + explanation of one stored transaction: via the API, else the in-process scorer.

    Returns {"ok": bool, "source": ..., "response": {...}, "error": str}. The API is called with
    ``persist=false``, so explaining a transaction never changes the store.
    """
    raw = raw_row(tid, split)
    if raw is None:
        return {
            "ok": False,
            "error": "The full transaction record is not available (only batch-scored windows keep "
            "every input column), so it cannot be re-scored or explained here.",
        }
    payload = payload_from_raw(raw)
    api = api_health()
    if api["state"] == "up":
        try:
            r = httpx.post(
                f"{settings().fraudlens_api_url.rstrip('/')}/score",
                params={"persist": "false"},
                json=payload,
                timeout=20,
            )
            if r.status_code == 200:
                return {"ok": True, "source": "API", "response": r.json()}
            api_error = f"API returned HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            api_error = f"API call failed ({type(exc).__name__})"
    else:
        api_error = api["detail"]
    b, berr = bundle()
    e, eerr = engine()
    if b is None or e is None:
        return {"ok": False, "error": f"{api_error}; in-process scoring unavailable: {berr or eerr}"}
    versions = list_versions(settings().models_dir)
    sc = _scorer_cached(str(versions[-1]), settings().database_url)
    s = sc.score(payload_from_raw_to_row(payload))
    resp = asdict(s) | {"model_version": b.version, "threshold": b.threshold}
    resp["fraud_probability"] = resp.pop("probability")
    resp["risk_band"] = resp.pop("band")
    resp["is_flagged"] = resp.pop("flagged")
    resp["history_rows_used"] = resp.pop("history_rows")
    return {
        "ok": True,
        "source": "in-process scorer (API not running)",
        "api_note": api_error,
        "response": resp,
    }


def payload_from_raw_to_row(payload: dict) -> dict:
    """Validate a payload with the API's request model and return the scorer's row."""
    from fraud_detection.serving.schemas import TransactionIn

    return TransactionIn.model_validate(payload).to_row()


def labelled(codes: list[dict]) -> list[dict]:
    """Reason codes with display labels in place of the descriptions (presentation copy only)."""
    return [{**c, "description": reason_label(c["feature"])} for c in codes]


def narrative(resp: dict) -> str:
    return explain_text(
        labelled(resp["reasons"]),
        resp["fraud_probability"],
        resp["threshold"],
        resp.get("other_inputs_log_odds"),
    )


def label_text(is_fraud, split: str) -> str:
    if split not in LABELLED:
        return "No label (unlabelled period)"
    if is_fraud is None or is_fraud != is_fraud:
        return "—"
    return "Fraud (dataset label)" if int(is_fraud) == 1 else "Not fraud (dataset label)"


def clear_caches() -> None:
    st.cache_data.clear()


@dataclass
class Context:
    engine: Engine
    bundle: ModelBundle
    version: str
    scope: str
    threshold: float


def require(need_store: bool = True) -> Context | None:
    """Common page prelude: the model, and (usually) the store. Shows why if missing."""
    import ui

    b, berr = bundle()
    e, eerr = engine()
    if b is None:
        ui.note(
            "<b>No model available.</b> Scores, explanations and model results cannot be shown until a "
            "trained model is in place.",
            "crit",
        )
        st.caption(f"Setup detail: {berr} See docs/execution.md.")
        return None
    if need_store and e is None:
        ui.note(
            "<b>Transaction store unavailable.</b> Scored transactions and investigation cases are kept in "
            "the transaction store, which this deployment cannot reach. Fraud Intelligence, Model Lab and "
            "Model Operations still work.",
            "crit",
        )
        st.caption(
            f"Setup detail: {eerr} The store needs FRAUDLENS_DATABASE_URL, loaded history and batch "
            "scores; see docs/dashboard.md."
        )
        return None
    scope = st.session_state.get("scope", "holdout")
    return Context(e, b, b.version, scope, b.threshold)


@st.cache_data(ttl=30, show_spinner=False)
def band_by(scope: str, version: str, column: str) -> pd.DataFrame:
    """Counts by risk band and one transaction attribute (e.g. product_cd)."""
    e, _ = engine()
    if e is None or column not in transactions.c:
        return pd.DataFrame()
    t, p = transactions, predictions
    col = t.c[column]
    q = (
        select(
            col.label("value"), p.c.risk_band, func.count().label("n"), func.sum(t.c.is_fraud).label("fraud")
        )
        .select_from(t.join(p, p.c.transaction_id == t.c.transaction_id))
        .where(and_(t.c.split == scope, p.c.model_version == version))
        .group_by(col, p.c.risk_band)
    )
    with e.connect() as c:
        df = pd.DataFrame(c.execute(q).fetchall(), columns=["value", "band", "n", "fraud"])
    df["value"] = df["value"].fillna("unknown").astype(str)
    df["fraud"] = pd.to_numeric(df["fraud"]).fillna(0)
    return df


INTEL_COLUMNS = [
    schema.ID_COL,
    schema.TIME_COL,
    schema.AMOUNT_COL,
    schema.TARGET_COL,
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
    "has_identity",
]


@st.cache_data(ttl=3600, show_spinner="Loading the labelled transactions…")
def labelled_frame() -> pd.DataFrame | None:
    """The labelled file's descriptive columns + time window, with derived families (read once)."""
    from fraud_detection.features.engineering import _BROWSER, _DEVICE, _OS, _family

    s = settings()
    path = s.interim_dir / "train_merged.parquet"
    man_path = s.processed_dir / "split_manifest.parquet"
    if not path.is_file() or not man_path.is_file():
        return None
    df = pd.read_parquet(path, columns=INTEL_COLUMNS)
    df = df.merge(pd.read_parquet(man_path), on=schema.ID_COL, how="left")
    df["browser_family"] = _family(df["id_31"], _BROWSER)
    df["os_family"] = _family(df["id_30"], _OS)
    df["device_family"] = _family(df["DeviceInfo"], _DEVICE)
    df["day"] = (df[schema.TIME_COL] // DAY).astype(int)
    df["week"] = (df[schema.TIME_COL] // (7 * DAY)).astype(int)
    df["rel_hour"] = ((df[schema.TIME_COL] // 3600) % 24).astype(int)
    df["rel_weekday"] = ((df[schema.TIME_COL] // DAY) % 7).astype(int)
    df["has_identity"] = df["has_identity"].map({1: "identity record", 0: "no identity record"})
    return df.drop(columns=["id_30", "id_31", "DeviceInfo"])


def wilson(successes: float, n: float) -> tuple[float, float]:
    from fraud_detection.analysis.stats import wilson_interval

    lo, hi = wilson_interval(successes, n)
    return float(lo), float(hi)
