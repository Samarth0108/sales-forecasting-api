# 📊 Sales Forecasting System — End-to-End Time Series API

A production-ready forecasting system that trains **SARIMA, Prophet, XGBoost, and LSTM** models, automatically selects the best performer, and exposes predictions via a clean **FastAPI REST API**.

---

## 🗂️ Project Structure

```
sales_forecasting_api/
│
├── data/
│   ├── sales_data.xlsx          ← raw data (place here)
│   └── processed_data.csv       ← auto-generated after preprocessing
│
├── models/
│   ├── __init__.py
│   ├── base_model.py            ← abstract base class
│   ├── sarima_model.py          ← SARIMA / ARIMA
│   ├── prophet_model.py         ← Facebook Prophet
│   ├── xgboost_model.py         ← XGBoost with lag features
│   ├── lstm_model.py            ← LSTM deep learning
│   └── saved/                   ← trained model files (auto-created)
│
├── api/
│   ├── __init__.py
│   └── main.py                  ← FastAPI application
│
├── notebooks/
│   ├── eda.py                   ← Exploratory Data Analysis
│   └── plots/                   ← auto-generated EDA plots
│
├── tests/
│   └── test_api.py              ← pytest test suite
│
├── logs/                        ← training & API logs (auto-created)
│
├── config.py                    ← ⚙️ Central config (tune here)
├── data_preprocessing.py        ← Data loading, cleaning, features
├── model_selector.py            ← Train-eval-compare all models
├── train_pipeline.py            ← Full training pipeline script
├── run_server.py                ← API server launcher
└── requirements.txt
```

---

## ⚙️ Setup

### 1. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Prophet and TensorFlow are large packages. Install may take 3–5 minutes.

---

## 🚀 Step-by-step Usage

### Step 1 — Train all models

```bash
python train_pipeline.py
```

This will:
- Load and preprocess `data/sales_data.xlsx`
- Resample to weekly frequency per state
- Engineer features (lags, rolling stats, calendar, holidays)
- Train & evaluate 4 models on each of 43 states
- Auto-select the best model (lowest MAPE on hold-out)
- Save trained models to `models/saved/`
- Write `models/saved/training_summary.json`

> ⏱️ Training all 43 states takes ~15–30 minutes depending on hardware (LSTM is slowest).

### Step 2 — Start the API server

```bash
python run_server.py
```

API will be live at: **http://localhost:8000**

Interactive docs: **http://localhost:8000/docs**

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/api/v1/states` | List all states with trained models |
| GET | `/api/v1/forecast/{state}` | 8-week forecast for a state |
| GET | `/api/v1/forecast/{state}?weeks=12` | Custom forecast horizon (max 26) |
| GET | `/api/v1/forecast/{state}/all_models` | Forecast from all 4 models |
| GET | `/api/v1/models/summary` | Best model + metrics per state |
| POST | `/api/v1/retrain` | Trigger background retraining |

### Example Requests

```bash
# Get forecast for California
curl http://localhost:8000/api/v1/forecast/California

# Get 12-week forecast
curl "http://localhost:8000/api/v1/forecast/Texas?weeks=12"

# Compare all models
curl http://localhost:8000/api/v1/forecast/New%20York/all_models

# List all available states
curl http://localhost:8000/api/v1/states
```

### Example Response (`/api/v1/forecast/California`)

```json
{
  "state": "California",
  "model_used": "prophet",
  "weeks": 8,
  "forecast": [
    { "week": 1, "date": "2024-01-07", "forecast": 452300000.00 },
    { "week": 2, "date": "2024-01-14", "forecast": 448700000.00 },
    ...
  ],
  "metrics": {
    "mae": 12500000,
    "rmse": 15800000,
    "mape": 2.8
  }
}
```

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

---

## 📊 Run EDA

```bash
python notebooks/eda.py
```

Generates plots in `notebooks/plots/`:
- `top5_states_trend.png` — sales trends for top 5 states
- `monthly_seasonality.png` — seasonal patterns
- `sales_distribution_boxplot.png` — distribution per state
- `california_lag_correlations.png` — lag feature analysis

---

## 🏗️ Model Details

### SARIMA
- Order: (1,1,1) with seasonal order (1,1,1,52)
- Weekly seasonality (52 periods/year)
- Auto-falls back to ARIMA(1,1,1) if SARIMA fails

### Prophet
- Multiplicative seasonality mode
- US holiday effects built in
- 95% confidence intervals

### XGBoost
- Lag features: t-1, t-7, t-30 weeks
- Rolling mean/std: 4, 8, 12 week windows
- Calendar: day-of-week, month, week-of-year
- Holiday flag (US federal holidays)
- Recursive multi-step prediction

### LSTM
- 2-layer LSTM (64 → 32 units) with Dropout(0.2)
- Lookback window: 12 weeks
- MinMax scaled inputs
- Recursive prediction for multi-step horizon

---

## ⚙️ Configuration

All tuneable parameters live in `config.py`:

```python
FORECAST_HORIZON_WEEKS = 8      # weeks to forecast
VALIDATION_WEEKS       = 8      # hold-out for model selection
LSTM_LOOKBACK          = 12     # LSTM input sequence length
LSTM_EPOCHS            = 50     # training epochs
LAG_WEEKS              = [1, 7, 30]
ROLLING_WINDOWS        = [4, 8, 12]
```

---

## 📝 Feature Engineering Summary

| Feature | Description |
|---------|-------------|
| `lag_1` | Sales 1 week ago |
| `lag_7` | Sales 7 weeks ago |
| `lag_30` | Sales 30 weeks ago |
| `roll_mean_4/8/12` | Rolling mean over 4/8/12 weeks |
| `roll_std_4/8/12` | Rolling std over 4/8/12 weeks |
| `dow` | Day of week (0=Mon) |
| `month` | Month of year |
| `week` | ISO week number |
| `year` | Year |
| `is_holiday` | 1 if US federal holiday, else 0 |

---

## 📦 Tech Stack

- **Data**: pandas, numpy, openpyxl
- **Models**: statsmodels (SARIMA), prophet, xgboost, tensorflow/keras
- **API**: FastAPI, uvicorn, pydantic
- **Testing**: pytest, httpx
