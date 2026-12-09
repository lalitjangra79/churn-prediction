"""Tests for SHAP explanations, feature grouping and model selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from src.config import RAW_FEATURES
from src.data import generate_customers
from src.explain import (
    ChurnExplainer,
    FEATURE_LABELS,
    YES_NO_FEATURES,
    merge_by_feature,
    plot_shap_summary,
    split_encoded_name,
)
from src.features import build_model_pipeline, transform_matrix
from src.predict import ChurnPredictor
from src.train import choose_model


# --------------------------------------------------------------------------- #
# Name splitting and merging
# --------------------------------------------------------------------------- #
def test_split_encoded_name_one_hot_and_plain():
    assert split_encoded_name("Contract_Month-to-month") == ("Contract", "Month-to-month")
    assert split_encoded_name("InternetService_Fiber optic") == ("InternetService", "Fiber optic")
    assert split_encoded_name("tenure") == ("tenure", None)
    assert split_encoded_name("MonthlyCharges") == ("MonthlyCharges", None)


def test_merge_by_feature_sums_one_hot_columns():
    names = ["Contract_Month-to-month", "Contract_Two year", "tenure"]
    values = [0.1, 0.2, 0.3]
    merged = merge_by_feature(values, names)

    assert merged["Contract"] == pytest.approx(0.3)
    assert merged["tenure"] == pytest.approx(0.3)


# --------------------------------------------------------------------------- #
# Global importance groups one-hot columns
# --------------------------------------------------------------------------- #
def test_global_importance_groups_one_hot_columns():
    names = ["Contract_Month-to-month", "Contract_Two year", "tenure"]
    explainer = ChurnExplainer(None, np.zeros((2, 3)), names)
    shap_values = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])

    rows = explainer.global_importance(shap_values, top_n=10)
    by_feature = {row["feature"]: row["mean_abs_shap"] for row in rows}

    # Contract: per row sum of abs = 0.3, averaged over 2 rows = 0.3.
    assert by_feature["Contract"] == pytest.approx(0.3)
    assert by_feature["tenure"] == pytest.approx(0.3)


def test_global_importance_respects_top_n():
    names = [f"f{i}" for i in range(5)]
    explainer = ChurnExplainer(None, np.zeros((1, 5)), names)
    shap_values = np.ones((1, 5))
    rows = explainer.global_importance(shap_values, top_n=3)

    assert len(rows) == 3
    assert all(row["mean_abs_shap"] == pytest.approx(1.0) for row in rows)


# --------------------------------------------------------------------------- #
# Local factors
# --------------------------------------------------------------------------- #
def test_local_factors_returns_top_n_with_readable_names():
    names = ["Contract_Month-to-month", "tenure", "Partner"]
    explainer = ChurnExplainer(None, np.zeros((1, 3)), names)
    shap_row = np.array([0.1, 0.05, 0.9])
    encoded = np.array([1.0, 5.0, 1.0])
    raw = {"Partner": "Yes"}

    factors = explainer.local_factors(shap_row, encoded, raw, top_n=1)

    assert len(factors) == 1
    assert factors[0]["feature"] == "Partner"
    assert factors[0]["factor"] == "Has a partner: yes"
    assert factors[0]["direction"] == "raises risk"
    assert "text" in factors[0]


def test_local_factors_merges_one_hot_contributions():
    names = ["Contract_Month-to-month", "Contract_Two year", "tenure"]
    explainer = ChurnExplainer(None, np.zeros((1, 3)), names)
    # Both one-hot columns active-ish contributions sum to 0.6 for Contract.
    shap_row = np.array([0.4, 0.2, -0.1])
    encoded = np.array([1.0, 0.0, 5.0])

    factors = explainer.local_factors(shap_row, encoded, None, top_n=5)
    by_feature = {row["feature"]: row["effect"] for row in factors}

    assert by_feature["Contract"] == pytest.approx(0.6)
    assert by_feature["tenure"] == pytest.approx(-0.1)


# --------------------------------------------------------------------------- #
# SHAP plot
# --------------------------------------------------------------------------- #
def test_plot_shap_summary_writes_a_file(tmp_path):
    rows = [
        {"label": "Customer tenure", "mean_abs_shap": 0.5},
        {"label": "Monthly charges", "mean_abs_shap": 0.2},
    ]
    path = plot_shap_summary(rows, tmp_path / "shap.png")

    assert path.exists()
    assert path.stat().st_size > 0


# --------------------------------------------------------------------------- #
# Predictor integration
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def fitted_predictor():
    df = generate_customers(n_customers=300, seed=12)
    X = df.drop(columns=["Churn", "customerID"])
    y = (df["Churn"] == "Yes").astype(int)

    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"), scale_numeric=True
    )
    pipeline.fit(X, y)
    encoded, names = transform_matrix(pipeline, X)
    base = clone(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    ).fit(encoded, y)
    explainer = ChurnExplainer(base, encoded[:50], names)
    return ChurnPredictor(
        pipeline, threshold=0.4, explainer=explainer, metadata={"model_name": "LogisticRegression"}
    ), X


def test_predictor_explain_one_returns_five_factors(fitted_predictor):
    predictor, X = fitted_predictor
    customer = X.iloc[0].to_dict()

    result = predictor.explain_one(customer, top_n=5)

    assert len(result["factors"]) <= 5
    assert "log_odds" in result
    assert "base_log_odds" in result
    assert all("text" in factor for factor in result["factors"])


def test_predictor_explain_one_without_explainer_raises(fitted_predictor):
    predictor, X = fitted_predictor
    # Build a predictor without an explainer.
    no_explainer = ChurnPredictor(
        predictor.pipeline, threshold=predictor.threshold, metadata=predictor.metadata
    )
    customer = X.iloc[0].to_dict()

    with pytest.raises(ValueError, match="No SHAP explainer"):
        no_explainer.explain_one(customer)


# --------------------------------------------------------------------------- #
# Model selection
# --------------------------------------------------------------------------- #
def test_choose_model_keeps_simpler_model_on_a_tie():
    comparison = pd.DataFrame(
        [
            {"model": "GradientBoosting", "pr_auc_mean": 0.660, "pr_auc_std": 0.020},
            {"model": "LogisticRegression", "pr_auc_mean": 0.659, "pr_auc_std": 0.016},
            {"model": "DummyBaseline", "pr_auc_mean": 0.265, "pr_auc_std": 0.0001},
        ]
    ).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)

    name, selection = choose_model(comparison)

    assert name == "LogisticRegression"
    assert selection["within_one_std"] is True


def test_choose_model_keeps_clear_winner():
    comparison = pd.DataFrame(
        [
            {"model": "GradientBoosting", "pr_auc_mean": 0.800, "pr_auc_std": 0.020},
            {"model": "LogisticRegression", "pr_auc_mean": 0.660, "pr_auc_std": 0.016},
            {"model": "DummyBaseline", "pr_auc_mean": 0.265, "pr_auc_std": 0.0001},
        ]
    ).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)

    name, selection = choose_model(comparison)

    assert name == "GradientBoosting"
    assert selection["within_one_std"] is False


def test_choose_model_never_picks_the_dummy():
    comparison = pd.DataFrame(
        [
            {"model": "DummyBaseline", "pr_auc_mean": 0.990, "pr_auc_std": 0.0001},
            {"model": "LogisticRegression", "pr_auc_mean": 0.660, "pr_auc_std": 0.016},
        ]
    ).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)

    name, _ = choose_model(comparison)

    assert name != "DummyBaseline"
    assert name == "LogisticRegression"


def test_yes_no_features_are_recognised():
    assert "Partner" in YES_NO_FEATURES
    assert FEATURE_LABELS["Partner"] == "Has a partner"
