"""
train_pipeline.py
─────────────────
End-to-end training pipeline:
  1. Preprocess data
  2. For each state: evaluate all models → pick best → retrain on full data → save
  3. Write a summary JSON of best models and metrics
"""
import json
import logging
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import ALL_MODELS, LOGS_DIR, MODEL_LSTM, MODEL_PROPHET, MODEL_SARIMA, MODEL_XGBOOST, MODELS_DIR
from data_preprocessing import get_state_df, list_states, load_and_preprocess
from model_selector import evaluate_all_models

logging.basicConfig(
    filename=LOGS_DIR / "training.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SUMMARY_PATH = MODELS_DIR / "training_summary.json"


def _get_model_instance(name: str):
    from models.sarima_model  import SarimaModel
    from models.prophet_model import ProphetModel
    from models.xgboost_model import XGBoostModel
    from models.lstm_model    import LSTMModel

    return {
        MODEL_SARIMA:  SarimaModel,
        MODEL_PROPHET: ProphetModel,
        MODEL_XGBOOST: XGBoostModel,
        MODEL_LSTM:    LSTMModel,
    }[name]()


def _model_save_path(state: str, model_name: str) -> Path:
    safe = state.replace(" ", "_")
    return MODELS_DIR / f"{safe}_{model_name}.pkl"


def train_all_states(df: pd.DataFrame) -> dict:
    states = list_states(df)
    summary = {}

    for state in tqdm(states, desc="Training states"):
        logger.info("=== %s ===", state)
        t0 = time.time()

        try:
            state_df = get_state_df(df, state)

            # Model selection on hold-out
            result = evaluate_all_models(state_df, state)
            best_name = result["best_model"]

            # Retrain best model on FULL data
            model = _get_model_instance(best_name)
            model.fit(state_df)

            # Persist
            save_path = _model_save_path(state, best_name)
            model.save(str(save_path))

            elapsed = round(time.time() - t0, 1)
            summary[state] = {
                "best_model":  best_name,
                "model_path":  str(save_path),
                "metrics":     result["metrics"],
                "elapsed_sec": elapsed,
            }
            logger.info("[%s] Done in %.1fs  best=%s", state, elapsed, best_name)

        except Exception as exc:
            logger.error("[%s] FAILED: %s", state, exc)
            summary[state] = {"error": str(exc)}

    return summary


def main():
    logger.info("Starting training pipeline")
    print("📦  Loading & preprocessing data …")
    df = load_and_preprocess(save=True)

    print(f"🏋️  Training models for {df['State'].nunique()} states …")
    summary = train_all_states(df)

    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    ok    = sum(1 for v in summary.values() if "error" not in v)
    fail  = len(summary) - ok
    print(f"\n✅  Done! {ok} states trained, {fail} failed.")
    print(f"📄  Summary saved → {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
