"""
Central configuration for the Sales Forecasting System.
"""
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "saved"
LOGS_DIR   = BASE_DIR / "logs"

# create dirs if missing
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Data ───────────────────────────────────────────────────────────────────
RAW_DATA_PATH       = DATA_DIR / "sales_data.xlsx"
PROCESSED_DATA_PATH = DATA_DIR / "processed_data.csv"

# ── Forecasting ────────────────────────────────────────────────────────────
FORECAST_HORIZON_WEEKS = 8          # weeks to forecast
VALIDATION_WEEKS       = 8          # hold-out period for model selection
FREQ                   = "W-SUN"    # weekly, ending Sunday

# ── Feature Engineering ────────────────────────────────────────────────────
LAG_WEEKS        = [1, 7, 30]       # lag features (in days relative to weekly freq, treated as weeks)
ROLLING_WINDOWS  = [4, 8, 12]       # rolling mean / std windows (in weeks)
COUNTRY_HOLIDAYS = "US"

# ── Model names ────────────────────────────────────────────────────────────
MODEL_SARIMA  = "sarima"
MODEL_PROPHET = "prophet"
MODEL_XGBOOST = "xgboost"
MODEL_LSTM    = "lstm"

ALL_MODELS = [MODEL_SARIMA, MODEL_PROPHET, MODEL_XGBOOST, MODEL_LSTM]

# ── SARIMA defaults ────────────────────────────────────────────────────────
SARIMA_ORDER         = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 52)   # weekly seasonality

# ── LSTM ───────────────────────────────────────────────────────────────────
LSTM_LOOKBACK  = 12    # weeks
LSTM_EPOCHS    = 50
LSTM_BATCH     = 16
LSTM_UNITS     = 64

# ── XGBoost ────────────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# ── API ────────────────────────────────────────────────────────────────────
API_HOST    = os.getenv("API_HOST", "0.0.0.0")
API_PORT    = int(os.getenv("API_PORT", "8000"))
API_VERSION = "v1"
