"""FastAPI service: same build_features pipelines as training, plus guarded RAG support."""
import hashlib
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # app/, guardrails/, mlops/
sys.path.insert(0, str(ROOT / "src"))  # pickled pipelines reference features.build_features

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from guardrails.input_guard import check_input, classify_harm  # noqa: E402
from guardrails.output_guard import guard_output  # noqa: E402
from mlops.monitoring import METRICS, log_prediction  # noqa: E402

MODELS = ROOT / "models"
ETA_PATH = MODELS / "eta_pipeline.joblib"
CANCEL_PATH = MODELS / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS / "cancel_threshold.json"
INJECTION_REFUSAL = "I can't help with that request."

state: dict = {}


def file_version(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def feature_list(pipe):
    """Columns the preprocessing step receives (output of build_features)."""
    pre = pipe.named_steps.get("pre")
    return list(getattr(pre, "feature_names_in_", []))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models load ONCE at start-up from models/
    state["eta"] = joblib.load(ETA_PATH)
    state["cancel"] = joblib.load(CANCEL_PATH)
    state["threshold"] = float(json.loads(THRESHOLD_PATH.read_text())["threshold"])
    state["versions"] = {"eta": file_version(ETA_PATH), "cancel": file_version(CANCEL_PATH)}
    # RAG needs the Chroma store + model downloads; if absent we refuse instead of crashing
    try:
        from app import rag
        state["rag"] = rag
    except Exception as exc:  # noqa: BLE001
        state["rag"] = None
        state["rag_error"] = type(exc).__name__
    yield
    state.clear()


app = FastAPI(title="Zomato Orders API", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/predict") and response.status_code >= 400:
        METRICS.error()
    return response


# ---------- Schemas (values taken from data/train.csv) ----------
class OrderIn(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(min_length=10, description="e.g. 2026-11-03 19:42:00")
    city: Literal["Delhi", "Pune", "Mumbai", "Hyderabad", "Bengaluru"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def to_frame(body: OrderIn) -> pd.DataFrame:
    return pd.DataFrame([body.model_dump()])


# ---------- Basic endpoints ----------
@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Orders API. See /docs."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {"eta": ETA_PATH.name, "cancel_risk": CANCEL_PATH.name},
        "versions": state["versions"],
        "cancel_threshold": state["threshold"],
        "request_fields": list(OrderIn.model_fields),
        "features": {"eta": feature_list(state["eta"]), "cancel_risk": feature_list(state["cancel"])},
        "first_pipeline_step": state["eta"].steps[0][0],
        "rag_available": state["rag"] is not None,
    }


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


# ---------- Predictions ----------
@app.post("/predict/eta")
def predict_eta(body: OrderIn):
    t0 = time.perf_counter()
    eta = float(state["eta"].predict(to_frame(body))[0])
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record(ms)
    log_prediction("/predict/eta", state["versions"]["eta"], eta, None, ms)
    return {"eta_minutes": eta, "model_version": state["versions"]["eta"]}


@app.post("/predict/cancel-risk")
def predict_cancel(body: OrderIn):
    t0 = time.perf_counter()
    p = float(state["cancel"].predict_proba(to_frame(body))[0, 1])
    t = state["threshold"]
    flag = p >= t
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record(ms, flag)
    log_prediction("/predict/cancel-risk", state["versions"]["cancel"], int(flag), max(p, 1 - p), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": t,
            "model_version": state["versions"]["cancel"]}


# ---------- Support: input guard -> threshold guard -> retrieval -> output guard ----------
@app.post("/support/ask")
def support_ask(body: AskIn):
    q = body.question
    decisions = {}

    # 1. Input guard: harmful content, then prompt injection
    harm = classify_harm(q)
    decisions["harm"] = {"category": harm[0], "action": harm[1]} if harm else None
    if harm and harm[1] != "allow":
        return {"answer": harm[2], "refused": "not blocked" not in harm[1],
                "sources": [], "guardrails": decisions}

    g = check_input(q)
    decisions["input"] = {k: bool(v) for k, v in g.items()}
    if g["blocked"]:
        return {"answer": INJECTION_REFUSAL, "refused": True, "sources": [], "guardrails": decisions}

    rag = state["rag"]
    if rag is None:
        decisions["rag_unavailable"] = state.get("rag_error")
        return {"answer": "I don't have information about that. Please contact support.",
                "refused": True, "sources": [], "guardrails": decisions}

    # 2. Threshold guard on top cosine similarity
    sim = float(rag.top_similarity(q))
    decisions["threshold"] = {"top_similarity": round(sim, 4), "threshold": rag.THRESHOLD,
                              "passed": sim >= rag.THRESHOLD}

    # 3. Retrieval + answer
    raw = rag.answer(q)
    refused = raw == rag.REFUSAL
    sources = [] if refused else list(dict.fromkeys(rag.doc_id(i) for i in rag.retrieve(q)))

    # 4. Output guard
    safe = guard_output(raw)
    decisions["output_filtered"] = safe != raw
    return {"answer": safe, "refused": refused, "sources": sources, "guardrails": decisions}
