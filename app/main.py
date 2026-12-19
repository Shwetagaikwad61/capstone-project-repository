import json
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

import joblib
import pandas as pd
from fastapi import FastAPI, Request

from app.schemas import OrderInput, SupportQuestion
from mlops.monitoring import PredictionMonitor

from app.portfolio import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    models_dir = Path("models")
    app.state.eta_model = joblib.load(models_dir / "eta_pipeline.joblib")
    app.state.cancel_model = joblib.load(models_dir / "cancel_pipeline.joblib")

    threshold_config = json.loads(
        (models_dir / "cancel_threshold.json").read_text(encoding="utf-8")
    )
    app.state.cancel_threshold = float(threshold_config["threshold"])

    confidence_data = json.loads(
        (models_dir / "eta_confidence.json").read_text(encoding="utf-8")
    )
    app.state.eta_confidence = confidence_data["eta_fraction_within_10_minutes"]
    app.state.monitor = PredictionMonitor()
    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)

# Cached loaders can still create duplicate models on concurrent first requests.
_support_lock = Lock()


@app.middleware("http")
async def monitor_predictions(request: Request, call_next):
    endpoint = request.url.path
    if request.method != "POST" or endpoint not in {
        "/predict/eta", "/predict/cancel-risk"
    }:
        return await call_next(request)

    started = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        latency_ms = (perf_counter() - started) * 1000
        event = getattr(request.state, "prediction_event", {})
        request.app.state.monitor.record(
            endpoint=endpoint,
            model_version=request.app.version,
            prediction=event.get("prediction"),
            confidence=event.get("confidence"),
            latency_ms=latency_ms,
            status_code=status_code,
            cancel_flag=event.get("cancel_flag"),
        )


@app.get("/")
def home():
    return {"message": "Welcome to the Zomato Order Intelligence API."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def model_info(request: Request):
    models = {}
    for name, pipeline in (
        ("eta", request.app.state.eta_model),
        ("cancel_risk", request.app.state.cancel_model),
    ):
        models[name] = {
            "name": type(pipeline.named_steps["model"]).__name__,
            "version": request.app.version,
            "features": pipeline.named_steps["preprocess"].get_feature_names_out().tolist(),
        }

    return {
        "models": models,
        "order_fields": list(OrderInput.model_fields),
        "cancel_threshold": request.app.state.cancel_threshold,
    }


@app.post("/predict/eta")
def predict_eta(order: OrderInput, request: Request):
    frame = pd.DataFrame([order.model_dump(mode="json")])
    eta = float(request.app.state.eta_model.predict(frame)[0])

    request.state.prediction_event = {
        "prediction": eta,
        "confidence": request.app.state.eta_confidence,
    }
    return {"eta_minutes": eta, "model_version": request.app.version}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderInput, request: Request):
    frame = pd.DataFrame([order.model_dump(mode="json")])
    probability = float(request.app.state.cancel_model.predict_proba(frame)[0, 1])
    threshold = request.app.state.cancel_threshold
    flag = probability >= threshold

    request.state.prediction_event = {
        "prediction": int(flag),
        "confidence": probability,
        "cancel_flag": flag,
    }
    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": request.app.version,
    }


@app.post("/support/ask")
def ask_support(payload: SupportQuestion):
    if not Path("chroma_store").is_dir():
        return {
            "answer": "I don't have information about that. Please contact support.",
            "refused": True,
            "sources": [],
            "similarity": None,
            "threshold_passed": None,
            "guardrails": {"policy_index_available": False},
        }

    with _support_lock:
        try:
            from app.support import answer

            return answer(payload.question)
        except (OSError, MemoryError) as exc:
            if isinstance(exc, OSError) and not (
                getattr(exc, "winerror", None) == 1455
                or "os error 1455" in str(exc).lower()
            ):
                raise
            # Keep the chat response contract without bypassing the guardrails.
            return {
                "answer": "AI support is temporarily out of memory. Close unused apps and retry.",
                "refused": True,
                "sources": [],
                "similarity": None,
                "threshold_passed": None,
                "guardrails": {"model_available": False, "reason": "low_memory"},
            }


@app.get("/metrics")
def metrics(request: Request):
    return request.app.state.monitor.snapshot()
