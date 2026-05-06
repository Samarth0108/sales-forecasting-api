"""
tests/test_api.py
─────────────────
Basic API smoke tests using pytest + httpx.
Run:  pytest tests/ -v
"""
import pytest
from fastapi.testclient import TestClient

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_list_states_before_training():
    """If models haven't been trained, should return 503."""
    from config import MODELS_DIR
    summary = MODELS_DIR / "training_summary.json"
    if not summary.exists():
        r = client.get("/api/v1/states")
        assert r.status_code == 503
    else:
        r = client.get("/api/v1/states")
        assert r.status_code == 200
        assert "states" in r.json()


def test_forecast_unknown_state():
    from config import MODELS_DIR
    if not (MODELS_DIR / "training_summary.json").exists():
        pytest.skip("Models not trained")
    r = client.get("/api/v1/forecast/NonExistentState")
    assert r.status_code == 404


def test_forecast_valid_state():
    from config import MODELS_DIR
    import json
    summary_path = MODELS_DIR / "training_summary.json"
    if not summary_path.exists():
        pytest.skip("Models not trained")

    with open(summary_path) as f:
        summary = json.load(f)

    trained = [s for s, v in summary.items() if "error" not in v]
    if not trained:
        pytest.skip("No trained states available")

    state = trained[0]
    r = client.get(f"/api/v1/forecast/{state}")
    assert r.status_code == 200
    body = r.json()
    assert "forecast" in body
    assert len(body["forecast"]) == 8
    assert body["forecast"][0]["forecast"] >= 0
