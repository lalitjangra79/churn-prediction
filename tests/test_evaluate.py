"""Tests for calibration, risk bands, budget view, sensitivity and segments."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import BUSINESS
from src.data import generate_customers
from src.evaluate import (
    assign_bands,
    band_cutoffs,
    calibration_report,
    expected_profit,
    plot_calibration,
    profit_at_contact_rates,
    risk_band_table,
    segment_table,
    sensitivity_table,
    tenure_group,
)
from src.features import build_calibrated_pipeline, build_model_pipeline
from src.train import select_calibration


@pytest.fixture(scope="module")
def scores():
    """Labels with a learnable signal and probabilities that follow it."""
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 600)
    p = np.clip(y * 0.35 + rng.normal(0.35, 0.18, 600), 0.001, 0.999)
    return y, p


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def test_calibration_report_beats_the_naive_baseline(scores):
    y, p = scores
    report = calibration_report(y, p)

    base_rate = y.mean()
    assert report["brier_naive"] == pytest.approx(base_rate * (1 - base_rate))
    assert report["brier_score"] < report["brier_naive"]
    assert 0 < report["brier_skill_score"] < 1


def test_calibration_report_of_a_constant_guess_has_no_skill(scores):
    y, _ = scores
    constant = np.full(len(y), y.mean())
    report = calibration_report(y, constant)

    assert report["brier_score"] == pytest.approx(report["brier_naive"])
    assert report["brier_skill_score"] == pytest.approx(0.0)


def test_calibrated_pipeline_moves_probabilities_to_the_churn_rate():
    df = generate_customers(n_customers=900, seed=41)
    X = df.drop(columns=["Churn", "customerID"])
    y = (df["Churn"] == "Yes").astype(int)
    base_rate = float(y.mean())

    raw = build_model_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"), scale_numeric=True
    ).fit(X, y)
    calibrated = build_calibrated_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        scale_numeric=True, method="sigmoid", cv=3,
    ).fit(X, y)

    raw_mean = float(raw.predict_proba(X)[:, 1].mean())
    calibrated_mean = float(calibrated.predict_proba(X)[:, 1].mean())

    assert raw_mean > base_rate + 0.05, "balanced weights should push raw scores up"
    assert abs(calibrated_mean - base_rate) < abs(raw_mean - base_rate)
    assert calibrated.predict_proba(X)[:, 1].max() <= 1.0


def test_select_calibration_returns_the_lowest_brier():
    df = generate_customers(n_customers=600, seed=42)
    X = df.drop(columns=["Churn", "customerID"])
    y = (df["Churn"] == "Yes").astype(int)

    best, trials = select_calibration(
        X, y,
        estimator=LogisticRegression(max_iter=1000, class_weight="balanced"),
        scale_numeric=True, n_splits=3, seed=42, verbose=False,
    )

    assert {trial["method"] for trial in trials} == {"sigmoid", "isotonic"}
    assert len(best["probability"]) == len(y)
    assert best["brier_score"] == min(trial["brier_score"] for trial in trials)
    assert best["method"] == min(trials, key=lambda trial: trial["brier_score"])["method"]


def test_calibration_plot_is_written(tmp_path, scores):
    y, p = scores
    path = plot_calibration(y, p, tmp_path / "calibration.png")

    assert path.exists() and path.stat().st_size > 1000


# --------------------------------------------------------------------------- #
# Risk bands
# --------------------------------------------------------------------------- #
def test_band_cutoffs_give_fixed_band_sizes(scores):
    y, p = scores
    cutoffs = band_cutoffs(p)
    bands = assign_bands(p, cutoffs)
    table = {row["band"]: row for row in risk_band_table(y, p, cutoffs)}

    assert table["High"]["share"] == pytest.approx(0.10, abs=0.03)
    assert table["Medium"]["share"] == pytest.approx(0.20, abs=0.03)
    assert table["Low"]["share"] == pytest.approx(0.70, abs=0.03)
    assert sum(row["customers"] for row in table.values()) == len(y)
    assert set(bands) <= {"Low", "Medium", "High"}


def test_high_band_has_the_highest_observed_churn_rate(scores):
    y, p = scores
    table = {row["band"]: row for row in risk_band_table(y, p, band_cutoffs(p))}

    assert table["High"]["churn_rate"] > table["Medium"]["churn_rate"]
    assert table["Medium"]["churn_rate"] > table["Low"]["churn_rate"]


# --------------------------------------------------------------------------- #
# Budget view
# --------------------------------------------------------------------------- #
def test_profit_at_contact_rates_matches_manual_arithmetic(scores):
    y, p = scores
    rows = profit_at_contact_rates(y, p, monthly_revenue=70.0, rates=(0.10, 0.20, 0.30))
    assert [row["contact_rate"] for row in rows] == [0.10, 0.20, 0.30]

    contacted = int(round(0.10 * len(y)))
    order = np.argsort(-p)
    caught = int(y[order][:contacted].sum())
    wasted = contacted - caught
    saved = 70.0 * BUSINESS.remaining_months * BUSINESS.retention_success_rate
    net = caught * (saved - BUSINESS.offer_cost) - wasted * BUSINESS.offer_cost

    assert rows[0]["contacted"] == contacted
    assert rows[0]["churners_caught"] == caught
    assert rows[0]["net_profit"] == pytest.approx(net)


def test_bigger_campaign_catches_more_churners(scores):
    y, p = scores
    rows = profit_at_contact_rates(y, p, monthly_revenue=70.0, rates=(0.10, 0.20, 0.30))

    assert rows[0]["churners_caught"] < rows[1]["churners_caught"] < rows[2]["churners_caught"]
    assert rows[0]["precision"] >= rows[2]["precision"]


# --------------------------------------------------------------------------- #
# Sensitivity
# --------------------------------------------------------------------------- #
# Sensitivity and the profit formula live in tests/test_profit.py.


# --------------------------------------------------------------------------- #
# Segments
# --------------------------------------------------------------------------- #
def test_tenure_group_boundaries():
    assert tenure_group(0) == "New (0-6 months)"
    assert tenure_group(6) == "New (0-6 months)"
    assert tenure_group(7) == "Developing (7-24 months)"
    assert tenure_group(24) == "Developing (7-24 months)"
    assert tenure_group(25) == "Loyal (25+ months)"
    assert tenure_group(72) == "Loyal (25+ months)"


def test_segment_table_has_shares_and_actions():
    df = generate_customers(n_customers=1200, seed=43)
    y = (df["Churn"] == "Yes").astype(int)
    probability = np.clip(np.where(y == 1, 0.6, 0.3), 0.0, 1.0) + 0.01

    rows = segment_table(df, y, probability)

    assert rows, "the table must not be empty"
    assert {row["contract"] for row in rows} <= {"Month-to-month", "One year", "Two year"}
    assert sum(row["customers"] for row in rows) == len(df)
    assert sum(row["share"] for row in rows) == pytest.approx(1.0)
    assert all(0.0 <= row["churn_rate"] <= 1.0 for row in rows)
    assert all(row["recommended_action"].strip() for row in rows)

    monthly_new = next(row for row in rows
                       if row["contract"] == "Month-to-month"
                       and row["tenure_group"] == "New (0-6 months)")
    two_year_loyal = next(row for row in rows
                          if row["contract"] == "Two year"
                          and row["tenure_group"] == "Loyal (25+ months)")
    assert monthly_new["churn_rate"] > two_year_loyal["churn_rate"]
