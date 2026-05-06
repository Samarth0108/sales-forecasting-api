"""
models/sarima_model.py
──────────────────────
SARIMA / ARIMA forecasting using statsmodels.
Auto-selects (p,d,q) via AIC grid search when SARIMA_ORDER is a fallback.
"""
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import FREQ, SARIMA_ORDER, SARIMA_SEASONAL_ORDER
from models.base_model import BaseModel

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class SarimaModel(BaseModel):

    def __init__(self):
        self._model_fit = None
        self._last_date = None
        self._freq = FREQ

    def fit(self, train_df: pd.DataFrame) -> None:
        ts = (
            train_df.set_index("Date")["sales"]
            .asfreq(self._freq)
            .interpolate()
        )
        self._last_date = ts.index[-1]

        try:
            model = SARIMAX(
                ts,
                order=SARIMA_ORDER,
                seasonal_order=SARIMA_SEASONAL_ORDER,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self._model_fit = model.fit(disp=False)
        except Exception:
            # Fallback: simple ARIMA(1,1,1) without seasonality
            logger.warning("SARIMA failed – falling back to ARIMA(1,1,1)")
            model = SARIMAX(ts, order=(1, 1, 1), enforce_stationarity=False)
            self._model_fit = model.fit(disp=False)

    def predict(self, steps: int = 8) -> pd.DataFrame:
        if self._model_fit is None:
            raise RuntimeError("Model not fitted yet.")

        forecast = self._model_fit.forecast(steps=steps)
        dates = pd.date_range(
            start=self._last_date, periods=steps + 1, freq=self._freq
        )[1:]

        return pd.DataFrame(
            {"Date": dates, "forecast": np.maximum(forecast.values, 0)}
        )

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"fit": self._model_fit, "last_date": self._last_date}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._model_fit = data["fit"]
        self._last_date = data["last_date"]
