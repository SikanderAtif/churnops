"""FastAPI inference service for churn prediction."""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.serving.model import ChurnModel
from src.serving.schemas import BatchRequest, BatchResponse, Customer, Prediction

ROOT = Path(__file__).resolve().parents[2]
INDEX_HTML = (Path(__file__).parent / "static/index.html").read_text()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("churnops.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.getenv("MODEL_DIR", ROOT / "models/serving"))
    app.state.model = ChurnModel(model_dir)
    m = app.state.model
    log.info("Loaded %s (%s, threshold %.2f) from %s", m.version, m.framework, m.threshold, model_dir)
    yield


app = FastAPI(
    title="ChurnOps API",
    description="Predicts the probability that a telecom customer will churn.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{ms:.1f}"
    if request.url.path.startswith("/predict"):
        log.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code, ms)
    return response


def _predictions(model: ChurnModel, customers: list[Customer]) -> list[Prediction]:
    probs = model.predict_proba([c.model_dump() for c in customers])
    return [
        Prediction(
            churn_probability=round(float(p), 4),
            will_churn=bool(p >= model.threshold),
            risk_level=model.risk_level(float(p)),
            threshold=model.threshold,
            model_version=model.version,
        )
        for p in probs
    ]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return INDEX_HTML


@app.get("/health", tags=["ops"])
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        return JSONResponse({"status": "unavailable", "model_loaded": False}, status_code=503)
    return {"status": "ok", "model_loaded": True, "model_version": model.version}


@app.get("/model", tags=["ops"])
def model_info(request: Request) -> dict:
    return request.app.state.model.metadata


@app.post("/predict", response_model=Prediction, tags=["predict"])
def predict(customer: Customer, request: Request) -> Prediction:
    return _predictions(request.app.state.model, [customer])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["predict"])
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    preds = _predictions(request.app.state.model, batch.customers)
    return BatchResponse(count=len(preds), predictions=preds)
