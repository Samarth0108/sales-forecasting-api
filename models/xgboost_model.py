"""
models/xgboost_model.py
───────────────────────
XGBoost regressor with engineered lag / rolling / calendar features.
Strictly uses time-series split (no data leakage).
"""
import logging
import pickle

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config import FREQ, LAG_WEEKS, ROLLING_WINDOWS, XGB_PARAMS
from models.base_model import BaseModel

logger = logging.getLogger(__name__)

FEATURE_COLS = (
    [f"lag_{l}" for l in LAG_WEEKS]
    + [f"roll_mean_{w}" for w in ROLLING_WINDOWS]
    + [f"roll_std_{w}"  for w in ROLLING_WINDOWS]
    + ["dow", "month", "week", "year", "is_holiday"]
)


class XGBoostModel(BaseModel):

    def __init__(self):
        self._model: XGBRegressor | None = None
        self._last_known: pd.Series | None = None   # last window of actual sales
        self._last_date = None
        self._freq = FREQ

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df.sort_values("Date").copy()
        self._last_date = df["Date"].iloc[-1]

        # Keep a window for recursive prediction
        max_lag = max(LAG_WEEKS)
        self._last_known = df["sales"].values[-max(max_lag, max(ROLLING_WINDOWS)):]

        available = [c for c in FEATURE_COLS if c in df.columns]
        df_clean = df.dropna(subset=available + ["sales"])

        X = df_clean[available].values
        y = df_clean["sales"].values

        self._model = XGBRegressor(**XGB_PARAMS)
        self._model.fit(X, y)
        self._feature_cols = available

    def predict(self, steps: int = 8) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Model not fitted yet.")

        dates = pd.date_range(
            start=self._last_date, periods=steps + 1, freq=self._freq
        )[1:]

        history = list(self._last_known)
        preds = []

        for date in dates:
            row = self._build_row(history, date)
            feat = np.array([[row[c] for c in self._feature_cols]])
            pred = float(self._model.predict(feat)[0])
            pred = max(pred, 0)
            preds.append(pred)
            history.append(pred)

        return pd.DataFrame({"Date": dates, "forecast": preds})

    # ── Feature builder ─────────────────────────────────────────────────────
    def _build_row(self, history: list, date: pd.Timestamp) -> dict:
        import holidays
        us_hols = holidays.country_holidays("US")

        n = len(history)
        row: dict = {}

        for lag in LAG_WEEKS:
            row[f"lag_{lag}"] = history[-lag] if n >= lag else 0.0

        for w in ROLLING_WINDOWS:
            window = history[-w:] if n >= w else history
            row[f"roll_mean_{w}"] = float(np.mean(window)) if window else 0.0
            row[f"roll_std_{w}"]  = float(np.std(window))  if window else 0.0

        row["dow"]        = date.dayofweek
        row["month"]      = date.month
        row["week"]       = date.isocalendar()[1]
        row["year"]       = date.year
        row["is_holiday"] = int(date in us_hols)

        return row

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "model":        self._model,
                "last_known":   self._last_known,
                "last_date":    self._last_date,
                "feature_cols": self._feature_cols,
            }, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._model        = data["model"]
        self._last_known   = data["last_known"]
        self._last_date    = data["last_date"]
        self._feature_cols = data["feature_cols"]
