from pathlib import Path
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402

FIXTURE = BACKEND_DIR / "tests" / "fixtures" / "latest_features_sample.csv"


def _fixture_row(ticker="RELIANCE.NS"):
    frame = pd.read_csv(FIXTURE)
    row = frame.loc[frame["Ticker"] == ticker].iloc[0].copy()
    row["Date"] = pd.to_datetime(row["Date"])
    return row


def _fake_latest_row(ticker):
    return _fixture_row(ticker), pd.DataFrame()


def test_health_and_model_load():
    client = TestClient(main.app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["models_loaded"] is True
    assert payload["status"] == "ok"


def test_stocks_and_model_info():
    client = TestClient(main.app)
    stocks = client.get("/stocks").json()
    assert stocks["count"] == 50
    assert any(s["ticker"] == "RELIANCE.NS" for s in stocks["stocks"])

    info = client.get("/model-info").json()
    assert info["base_feature_count"] == 66
    assert len(info["models"]) == 6


def test_feature_alignment_and_all_six_predictions(monkeypatch):
    monkeypatch.setattr(main, "get_latest_feature_row", _fake_latest_row)
    client = TestClient(main.app)

    for algorithm in ["random_forest", "xgboost"]:
        for horizon in [5, 10, 20]:
            response = client.post("/predict", json={
                "ticker": "RELIANCE.NS",
                "algorithm": algorithm,
                "horizon": horizon,
            })
            assert response.status_code == 200, response.text
            payload = response.json()
            scores = payload["model_scores"]
            assert set(scores) == {"stop", "time_expiry", "target"}
            assert np.isclose(sum(scores.values()), 1.0, atol=1e-5)
            assert payload["model_input_column_count"] == 81
            assert payload["input_feature_count"] == 66
            assert payload["trade_plan"]["indicative_stop_loss_price"] < payload["trade_plan"]["planned_entry_price"]
            assert payload["trade_plan"]["indicative_target_price"] > payload["trade_plan"]["planned_entry_price"]


def test_unknown_ticker_rejected():
    client = TestClient(main.app)
    response = client.post("/predict", json={
        "ticker": "NOTAREAL.NS",
        "algorithm": "xgboost",
        "horizon": 5,
    })
    assert response.status_code == 404


def _synthetic_history(periods=900):
    dates = pd.bdate_range("2015-01-01", periods=periods)
    x = np.arange(periods, dtype=float)
    close = 100.0 + 0.025 * x + 2.8 * np.sin(x / 23.0) + 0.8 * np.sin(x / 7.0)
    open_price = close * (1 + 0.0015 * np.sin(x / 4.0))
    high = np.maximum(open_price, close) * 1.009
    low = np.minimum(open_price, close) * 0.991
    volume = 100000 + (12000 * (1 + np.sin(x / 8.0))).astype(int)
    return pd.DataFrame({
        "Date": dates,
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    })


def test_live_feature_reconstruction_and_schema_alignment(monkeypatch):
    synthetic = _synthetic_history()
    monkeypatch.setattr(main, "_get_history", lambda ticker: synthetic.copy())
    main._cache.clear()

    row, merged = main._build_latest_features("RELIANCE.NS")
    assert all(feature in merged.columns for feature in main.BASE_FEATURES)
    assert np.isfinite(row[main.BASE_FEATURES].to_numpy(dtype=float)).all()

    matrix = main.build_model_input(row, "RELIANCE.NS", "xgboost", 5)
    assert matrix.shape == (1, 81)
    assert list(matrix.columns) == main.FEATURE_COLUMNS[5]["xgboost"]


def test_history_endpoint_with_mocked_provider(monkeypatch):
    synthetic = _synthetic_history(periods=260)
    monkeypatch.setattr(main, "_get_history", lambda ticker: synthetic.copy())
    client = TestClient(main.app)
    response = client.get("/history?ticker=RELIANCE.NS&limit=60")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ticker"] == "RELIANCE.NS"
    assert len(payload["bars"]) == 60
    assert payload["bars"][-1]["close"] > 0
