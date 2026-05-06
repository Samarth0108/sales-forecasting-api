"""
data_preprocessing.py
─────────────────────
Loads raw Excel data, handles missing dates/values, resamples to weekly
frequency, and returns a clean per-state DataFrame ready for modelling.
"""
import logging
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from config import (
    COUNTRY_HOLIDAYS,
    FREQ,
    LAG_WEEKS,
    LOGS_DIR,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    ROLLING_WINDOWS,
)

logging.basicConfig(
    filename=LOGS_DIR / "preprocessing.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Public API ──────────────────────────────────────────────────────────────

def load_and_preprocess(save: bool = True) -> pd.DataFrame:
    """
    Full pipeline: raw Excel → weekly resampled → feature-engineered DataFrame.

    Returns
    -------
    pd.DataFrame  with columns:
        State, Date, sales, lag_1, lag_7, lag_30,
        roll_mean_4, roll_std_4, …, dow, month, week, is_holiday
    """
    logger.info("Loading raw data from %s", RAW_DATA_PATH)
    raw = _load_raw(RAW_DATA_PATH)

    logger.info("Resampling to weekly frequency per state")
    weekly = _resample_weekly(raw)

    logger.info("Engineering features")
    featured = _engineer_features(weekly)

    if save:
        featured.to_csv(PROCESSED_DATA_PATH, index=False)
        logger.info("Saved processed data → %s", PROCESSED_DATA_PATH)

    return featured


def get_state_df(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """Return single-state subset sorted by date."""
    sdf = df[df["State"] == state].copy().sort_values("Date").reset_index(drop=True)
    if sdf.empty:
        raise ValueError(f"State '{state}' not found in data.")
    return sdf


def list_states(df: pd.DataFrame) -> list[str]:
    return sorted(df["State"].unique().tolist())


# ── Private helpers ─────────────────────────────────────────────────────────

def _load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()

    # Rename for consistency
    df = df.rename(columns={"Total": "sales"})
    df["Date"] = pd.to_datetime(df["Date"])

    # Drop rows where key columns are null
    before = len(df)
    df = df.dropna(subset=["State", "Date", "sales"])
    logger.info("Dropped %d rows with null State/Date/sales", before - len(df))

    # Remove duplicates (same state + date)
    df = df.drop_duplicates(subset=["State", "Date"])

    logger.info("Raw shape after cleaning: %s", df.shape)
    return df[["State", "Date", "sales"]]


def _resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample each state's time series to weekly (FREQ) frequency.
    Missing weeks are filled with linear interpolation then forward-fill.
    """
    frames = []
    for state, group in df.groupby("State"):
        g = (
            group.set_index("Date")["sales"]
            .resample(FREQ)
            .sum()          # aggregate multiple records in same week
        )

        # Complete the date range (fill any missing weeks)
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq=FREQ)
        g = g.reindex(full_idx)

        missing = g.isna().sum()
        if missing:
            logger.info("State %s: interpolating %d missing weeks", state, missing)

        g = g.interpolate(method="linear").ffill().bfill()

        frames.append(
            pd.DataFrame({"State": state, "Date": g.index, "sales": g.values})
        )

    return pd.concat(frames, ignore_index=True)


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag, rolling, calendar, and holiday features per state."""
    us_holidays = holidays.country_holidays(COUNTRY_HOLIDAYS)
    frames = []

    for state, group in df.groupby("State"):
        g = group.sort_values("Date").reset_index(drop=True).copy()

        # ── Lag features ──────────────────────────────────────────────────
        # LAG_WEEKS=[1,7,30] interpreted as n-week lags
        for lag in LAG_WEEKS:
            g[f"lag_{lag}"] = g["sales"].shift(lag)

        # ── Rolling statistics ────────────────────────────────────────────
        for w in ROLLING_WINDOWS:
            g[f"roll_mean_{w}"] = g["sales"].shift(1).rolling(w).mean()
            g[f"roll_std_{w}"]  = g["sales"].shift(1).rolling(w).std()

        # ── Calendar features ─────────────────────────────────────────────
        g["dow"]   = g["Date"].dt.dayofweek       # 0=Mon … 6=Sun
        g["month"] = g["Date"].dt.month
        g["week"]  = g["Date"].dt.isocalendar().week.astype(int)
        g["year"]  = g["Date"].dt.year

        # ── Holiday flag ──────────────────────────────────────────────────
        g["is_holiday"] = g["Date"].apply(lambda d: int(d in us_holidays))

        frames.append(g)

    out = pd.concat(frames, ignore_index=True)
    logger.info("Feature-engineered shape: %s", out.shape)
    return out


# ── CLI entry point ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_and_preprocess(save=True)
    print(f"Done. Shape: {df.shape}")
    print(df.head())
