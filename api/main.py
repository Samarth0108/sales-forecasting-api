"""
api/main.py
───────────
FastAPI REST API exposing forecasting endpoints.

Endpoints
─────────
GET  /                         → health check
GET  /api/v1/states            → list all available states
GET  /api/v1/forecast/{state}  → 8-week forecast for a state
GET  /api/v1/models/summary    → best model per state + metrics
POST /api/v1/retrain           → trigger retraining (async)
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel as PydanticModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    FORECAST_HORIZON_WEEKS,
    MODEL_LSTM,
    MODEL_PROPHET,
    MODEL_SARIMA,
    MODEL_XGBOOST,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sales Forecasting API",
    description="8-week sales forecast per US state (SARIMA / Prophet / XGBoost / LSTM)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SUMMARY_PATH = MODELS_DIR / "training_summary.json"


# ── Helper functions ────────────────────────────────────────────────────────

def _load_summary() -> dict:
    if not SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Models not yet trained. Run train_pipeline.py first.",
        )
    with open(SUMMARY_PATH) as f:
        return json.load(f)


def _load_model(state: str, model_name: str):
    """Load a persisted model from disk."""
    from models.sarima_model  import SarimaModel
    from models.prophet_model import ProphetModel
    from models.xgboost_model import XGBoostModel
    from models.lstm_model    import LSTMModel

    cls_map = {
        MODEL_SARIMA:  SarimaModel,
        MODEL_PROPHET: ProphetModel,
        MODEL_XGBOOST: XGBoostModel,
        MODEL_LSTM:    LSTMModel,
    }
    if model_name not in cls_map:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")

    safe = state.replace(" ", "_")
    path = MODELS_DIR / f"{safe}_{model_name}.pkl"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Model file not found: {path}")

    model = cls_map[model_name]()
    model.load(str(path))
    return model


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def health_check():
    return {"status": "ok", "service": "Sales Forecasting API", "version": "1.0.0"}


@app.get("/api/v1/states")
def list_states():
    """Return list of all states that have trained models."""
    summary = _load_summary()
    trained = [s for s, v in summary.items() if "error" not in v]
    return {"states": sorted(trained), "count": len(trained)}


@app.get("/api/v1/forecast/{state}")
def get_forecast(state: str, weeks: int = FORECAST_HORIZON_WEEKS):
    """
    Return 8-week sales forecast for the given state using the best model.

    Query params
    ─────────────
    weeks  : number of weeks to forecast (default 8, max 26)
    """
    weeks = min(max(weeks, 1), 26)

    summary = _load_summary()

    # Case-insensitive state lookup
    state_map = {s.lower(): s for s in summary}
    actual_state = state_map.get(state.lower())

    if actual_state is None:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")

    state_info = summary[actual_state]
    if "error" in state_info:
        raise HTTPException(status_code=503, detail=f"Model error for {actual_state}: {state_info['error']}")

    best_model = state_info["best_model"]

    try:
        model = _load_model(actual_state, best_model)
        forecast_df = model.predict(steps=weeks)
    except Exception as exc:
        logger.error("Prediction failed for %s: %s", actual_state, exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "state":      actual_state,
        "model_used": best_model,
        "weeks":      weeks,
        "forecast": [
            {
                "week":     i + 1,
                "date":     row["Date"].strftime("%Y-%m-%d"),
                "forecast": round(float(row["forecast"]), 2),
            }
            for i, row in forecast_df.iterrows()
        ],
        "metrics": state_info.get("metrics", {}).get(best_model, {}),
    }


@app.get("/api/v1/forecast/{state}/all_models")
def get_forecast_all_models(state: str, weeks: int = FORECAST_HORIZON_WEEKS):
    """Return forecasts from all successfully trained models for comparison."""
    weeks = min(max(weeks, 1), 26)
    summary = _load_summary()

    state_map = {s.lower(): s for s in summary}
    actual_state = state_map.get(state.lower())
    if actual_state is None:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")

    state_info = summary[actual_state]
    results = {}

    for model_name in [MODEL_SARIMA, MODEL_PROPHET, MODEL_XGBOOST, MODEL_LSTM]:
        try:
            model = _load_model(actual_state, model_name)
            forecast_df = model.predict(steps=weeks)
            results[model_name] = {
                "forecast": [
                    {
                        "week": i + 1,
                        "date": row["Date"].strftime("%Y-%m-%d"),
                        "forecast": round(float(row["forecast"]), 2),
                    }
                    for i, row in forecast_df.iterrows()
                ],
                "metrics": state_info.get("metrics", {}).get(model_name, {}),
            }
        except Exception as exc:
            results[model_name] = {"error": str(exc)}

    return {
        "state":      actual_state,
        "best_model": state_info.get("best_model"),
        "models":     results,
    }


@app.get("/api/v1/models/summary")
def models_summary():
    """Return training summary: best model + metrics per state."""
    return _load_summary()


class RetrainRequest(PydanticModel):
    states: list[str] | None = None   # None → retrain all


def _run_retraining(states: list[str] | None):
    """Background task: retrains models."""
    import subprocess, sys
    cmd = [sys.executable, "train_pipeline.py"]
    subprocess.run(cmd, cwd=Path(__file__).parent.parent)


@app.post("/api/v1/retrain")
def trigger_retrain(req: RetrainRequest, background_tasks: BackgroundTasks):
    """Kick off model retraining in the background."""
    background_tasks.add_task(_run_retraining, req.states)
    return {
        "status":  "retraining started",
        "states":  req.states or "all",
        "message": "Models will be updated in the background.",
    }
