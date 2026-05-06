"""
models/lstm_model.py
────────────────────
LSTM deep-learning model built with TensorFlow / Keras.
Uses a sliding window of LSTM_LOOKBACK weeks to predict the next week.
"""
import logging
import os
import pickle

import numpy as np
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # suppress TF info logs

from config import FREQ, LSTM_BATCH, LSTM_EPOCHS, LSTM_LOOKBACK, LSTM_UNITS
from models.base_model import BaseModel

logger = logging.getLogger(__name__)


class LSTMModel(BaseModel):

    def __init__(self):
        self._model  = None
        self._scaler = None
        self._last_window: np.ndarray | None = None
        self._last_date = None
        self._freq = FREQ

    def fit(self, train_df: pd.DataFrame) -> None:
        from sklearn.preprocessing import MinMaxScaler
        import tensorflow as tf

        series = train_df.sort_values("Date")["sales"].values.astype(float)
        self._last_date = train_df["Date"].max()

        # Scale
        self._scaler = MinMaxScaler()
        scaled = self._scaler.fit_transform(series.reshape(-1, 1)).flatten()

        # Build sequences
        X, y = [], []
        for i in range(LSTM_LOOKBACK, len(scaled)):
            X.append(scaled[i - LSTM_LOOKBACK: i])
            y.append(scaled[i])

        if len(X) == 0:
            raise ValueError("Not enough data to train LSTM (need >LSTM_LOOKBACK rows).")

        X = np.array(X).reshape(-1, LSTM_LOOKBACK, 1)
        y = np.array(y)

        # Build model
        self._model = tf.keras.Sequential([
            tf.keras.layers.LSTM(LSTM_UNITS, return_sequences=True,
                                 input_shape=(LSTM_LOOKBACK, 1)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(LSTM_UNITS // 2),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1),
        ])
        self._model.compile(optimizer="adam", loss="mse")
        self._model.fit(
            X, y,
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH,
            verbose=0,
            validation_split=0.1,
        )

        # Save last window for recursive prediction
        self._last_window = scaled[-LSTM_LOOKBACK:]

    def predict(self, steps: int = 8) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Model not fitted yet.")

        dates = pd.date_range(
            start=self._last_date, periods=steps + 1, freq=self._freq
        )[1:]

        window = self._last_window.copy()
        preds_scaled = []

        for _ in range(steps):
            inp = window[-LSTM_LOOKBACK:].reshape(1, LSTM_LOOKBACK, 1)
            pred = self._model.predict(inp, verbose=0)[0, 0]
            preds_scaled.append(pred)
            window = np.append(window, pred)

        preds = self._scaler.inverse_transform(
            np.array(preds_scaled).reshape(-1, 1)
        ).flatten()
        preds = np.maximum(preds, 0)

        return pd.DataFrame({"Date": dates, "forecast": preds})

    def save(self, path: str) -> None:
        # Save keras model separately; pickle the rest
        keras_path = str(path) + "_keras"
        self._model.save(keras_path)
        meta = {
            "scaler":       self._scaler,
            "last_window":  self._last_window,
            "last_date":    self._last_date,
            "keras_path":   keras_path,
        }
        with open(path, "wb") as f:
            pickle.dump(meta, f)

    def load(self, path: str) -> None:
        import tensorflow as tf
        with open(path, "rb") as f:
            meta = pickle.load(f)
        self._scaler      = meta["scaler"]
        self._last_window = meta["last_window"]
        self._last_date   = meta["last_date"]
        self._model       = tf.keras.models.load_model(meta["keras_path"])
