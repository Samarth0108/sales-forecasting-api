"""
models/prophet_model.py
───────────────────────
Facebook Prophet with weekly seasonality and US holidays.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json

from config import FREQ
from models.base_model import BaseModel

logger = logging.getLogger(__name__)


class ProphetModel(BaseModel):

    def __init__(self):
        self._model: Prophet | None = None
        self._last_date = None
        self._freq = FREQ

    def fit(self, train_df: pd.DataFrame) -> None:
        df_prophet = train_df[["Date", "sales"]].rename(
            columns={"Date": "ds", "sales": "y"}
        )
        self._last_date = df_prophet["ds"].max()

        self._model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            interval_width=0.95,
        )
        self._model.add_country_holidays(country_name="US")
        self._model.fit(df_prophet)

    def predict(self, steps: int = 8) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Model not fitted yet.")

        future = self._model.make_future_dataframe(periods=steps, freq=self._freq)
        forecast = self._model.predict(future)

        preds = forecast.tail(steps)[["ds", "yhat"]].rename(
            columns={"ds": "Date", "yhat": "forecast"}
        )
        preds["forecast"] = np.maximum(preds["forecast"].values, 0)
        return preds.reset_index(drop=True)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(model_to_json(self._model))

    def load(self, path: str) -> None:
        with open(path, "r") as f:
            self._model = model_from_json(f.read())
