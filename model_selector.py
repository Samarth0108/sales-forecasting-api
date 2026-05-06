"""
model_selector.py
─────────────────
Trains all models on a state's data, evaluates on the hold-out validation
period, and returns the best model name + its metrics.
"""
import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import (
    ALL_MODELS,
    LOGS_DIR,
    MODEL_LSTM,
    MODEL_PROPHET,
    MODEL_SARIMA,
    MODEL_XGBOOST,
    VALIDATION_WEEKS,
)

logging.basicConfig(
    filename=LOGS_DIR / "model_selection.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_all_models(state_df: pd.DataFrame, state: str) -> dict[str, Any]:
    """
    Train & evaluate all models. Returns dict with keys:
      best_model, metrics (per model), scores
    """
    from models.sarima_model   import SarimaModel
    from models.prophet_model  import ProphetModel
    from models.xgboost_model  import XGBoostModel
    from models.lstm_model     import LSTMModel

    # ── Train / validation split ─────────────────────────────────────────
    train = state_df.iloc[:-VALIDATION_WEEKS].copy()
    val   = state_df.iloc[-VALIDATION_WEEKS:].copy()

    model_classes = {
        MODEL_SARIMA:  SarimaModel,
        MODEL_PROPHET: ProphetModel,
        MODEL_XGBOOST: XGBoostModel,
        MODEL_LSTM:    LSTMModel,
    }

    metrics = {}

    for name, ModelClass in model_classes.items():
        try:
            logger.info("[%s] Training %s", state, name)
            model = ModelClass()
            model.fit(train)
            preds = model.predict(steps=VALIDATION_WEEKS)

            y_true = val["sales"].values
            y_pred = np.array(preds["forecast"].values)

            mae  = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mape = mean_absolute_percentage_error(y_true, y_pred)

            metrics[name] = {"mae": mae, "rmse": rmse, "mape": mape, "status": "ok"}
            logger.info("[%s] %s → MAPE=%.2f%%", state, name, mape)

        except Exception as exc:
            logger.warning("[%s] %s failed: %s", state, name, exc)
            metrics[name] = {"mae": np.inf, "rmse": np.inf, "mape": np.inf, "status": f"error: {exc}"}

    # Pick the model with the lowest MAPE among successful ones
    valid = {k: v for k, v in metrics.items() if v["status"] == "ok"}
    if not valid:
        raise RuntimeError(f"All models failed for state '{state}'.")

    best = min(valid, key=lambda k: valid[k]["mape"])
    logger.info("[%s] Best model: %s (MAPE=%.2f%%)", state, best, valid[best]["mape"])

    return {
        "best_model": best,
        "metrics": metrics,
        "state": state,
    }
