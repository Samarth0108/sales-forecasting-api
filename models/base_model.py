"""
models/base_model.py
────────────────────
Abstract base class that every forecasting model must implement.
"""
from abc import ABC, abstractmethod

import pandas as pd


class BaseModel(ABC):

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> None:
        """Train the model on the provided DataFrame (must contain 'Date' and 'sales')."""

    @abstractmethod
    def predict(self, steps: int) -> pd.DataFrame:
        """
        Generate *steps* future weekly forecasts.

        Returns
        -------
        pd.DataFrame  with columns  ['Date', 'forecast']
        """

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist model artefacts to disk."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model artefacts from disk."""
