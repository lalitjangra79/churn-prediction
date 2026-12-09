"""Tests for the scoring wrapper and the business-threshold logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import RAW_FEATURES
from src.data import generate_customers
from src.evaluate import best_threshold_by_profit, expected_profit
from src.features import build_model_pipeline
from src.predict import ChurnPredictor


@pytest.fixture(scope="module")
def fitted_predictor():
    df = generate_customers(n_customers=900, seed=31)
    X = df.drop(columns=["Churn", "customerID"])
    y = (df["Churn"] == "Yes").astype(int)

    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"), scale_numeric=True
    )
    pipeline.fit(X, y)
    return ChurnPredictor(pipeline, threshold=0.45, metadata={"model_name": "LogisticRegression"})


def test_predict_frame_output_contract(fitted_predictor):
    customers = generate_customers(n_customers=40, seed=32)
    scored = fitted_predictor.predict_frame(customers)

    assert len(scored) == 40
    assert scored["churn_probability"].between(0, 1).all()
    assert set(scored["churn_prediction"].unique()) <= {"Yes", "No"}
    assert set(scored["risk_band"].unique()) <= {"Low", "Medium", "High"}
    assert scored["customerID"].tolist() == customers["customerID"].tolist()


def test_predict_frame_requires_all_columns(fitted_predictor):
    customers = generate_customers(n_customers=12, seed=33).drop(columns=["TechSupport"])
    with pytest.raises(ValueError, match="Missing input column"):
        fitted_predictor.predict_frame(customers)


def test_predict_frame_rejects_empty_input(fitted_predictor):
    with pytest.raises(ValueError, match="empty"):
        fitted_predictor.predict_frame(pd.DataFrame(columns=RAW_FEATURES))


def test_risk_bands_follow_threshold(fitted_predictor):
    assert fitted_predictor.risk_band(0.90) == "High"
    assert fitted_predictor.risk_band(0.30) == "Medium"
    assert fitted_predictor.risk_band(0.01) == "Low"
    assert "Contact" in fitted_predictor.recommend(0.90)


def test_predict_one_returns_scalar_fields(fitted_predictor):
    row = generate_customers(n_customers=12, seed=34).drop(columns=["Churn", "customerID"])
    result = fitted_predictor.predict_one(row.iloc[0].to_dict())

    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["threshold"] == 0.45
    assert result["risk_band"] in {"Low", "Medium", "High"}


def test_artifact_roundtrip(tmp_path, fitted_predictor):
    import joblib

    path = tmp_path / "model.joblib"
    joblib.dump(
        {"pipeline": fitted_predictor.pipeline, "threshold": 0.45,
         "metadata": fitted_predictor.metadata},
        path,
    )
    loaded = ChurnPredictor.load(path)

    customers = generate_customers(n_customers=10, seed=35)
    pd.testing.assert_series_equal(
        loaded.predict_frame(customers)["churn_probability"],
        fitted_predictor.predict_frame(customers)["churn_probability"],
        check_names=False,
    )


def test_load_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        ChurnPredictor.load(tmp_path / "missing.joblib")


def test_expected_profit_matches_manual_arithmetic():
    y_true = np.array([1, 1, 0, 0, 1])
    y_prob = np.array([0.9, 0.2, 0.8, 0.1, 0.7])
    result = expected_profit(y_true, y_prob, threshold=0.5, monthly_revenue=100.0)

    # 2 true positives (0.9, 0.7), 1 false positive (0.8).
    assert result["contacted"] == 3
    saved = 100.0 * 12 * 0.35
    assert result["net_profit"] == pytest.approx(2 * (saved - 50) - 50)


def test_best_threshold_is_inside_the_grid():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    y_prob = np.clip(y_true * 0.4 + rng.normal(0.5, 0.15, 500), 0, 1)

    threshold, profit = best_threshold_by_profit(y_true, y_prob, monthly_revenue=70.0)

    assert 0.05 <= threshold <= 0.95
    assert profit > 0, "a useful model with these assumptions must show positive profit"
