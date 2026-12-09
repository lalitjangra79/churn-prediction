"""Tests for the profit formula and its explanation terms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import BUSINESS
from src.evaluate import expected_profit, profit_at_contact_rates, sensitivity_table


def test_tiny_hand_computed_campaign():
    """Two churners caught, one offer wasted, one churner missed.

    Business terms: offer 50, 12 months kept, monthly revenue 100,
    success rate 0.35.
    """
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.05])  # at 0.5: two TP, one FP, one FN
    business = BUSINESS.__class__(
        offer_cost=50.0, remaining_months=12.0, retention_success_rate=0.35
    )

    result = expected_profit(
        y_true, y_prob, threshold=0.5, monthly_revenue=100.0, business=business
    )

    revenue_kept = 2 * 100.0 * 12 * 0.35  # 840
    offer_spend = 3 * 50.0  # 150
    assert result["revenue_kept"] == pytest.approx(revenue_kept)
    assert result["offer_spend"] == pytest.approx(offer_spend)
    assert result["net_profit"] == pytest.approx(revenue_kept - offer_spend)  # 690
    assert result["contacted"] == 3
    assert result["saved_customers"] == pytest.approx(2 * 0.35)
    assert result["profit_per_contact"] == pytest.approx(690 / 3)


def test_a_saved_churner_earns_and_a_wasted_offer_only_costs():
    y_true = np.array([1, 0])
    business = BUSINESS.__class__(
        offer_cost=50.0, remaining_months=12.0, retention_success_rate=0.5
    )

    saved = expected_profit(
        y_true, np.array([0.9, 0.1]), threshold=0.5, monthly_revenue=100.0,
        business=business,
    )
    wasted = expected_profit(
        y_true, np.array([0.1, 0.9]), threshold=0.5, monthly_revenue=100.0,
        business=business,
    )

    # Kept revenue is 100 * 12 * 0.5 = 600, minus the 50 offer.
    assert saved["net_profit"] == pytest.approx(550.0)
    # A non-churner would have paid anyway: the offer is a pure cost.
    assert wasted["net_profit"] == pytest.approx(-50.0)
    assert wasted["revenue_kept"] == pytest.approx(0.0)


def test_higher_retention_rate_raises_profit():
    """The rate is the share of contacted churners who are saved.

    0.35 saves more churners than 0.30, so the profit must be higher.
    """
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, 400)
    y_prob = np.clip(y_true * 0.35 + rng.normal(0.35, 0.15, 400), 0.01, 0.99)

    low = expected_profit(
        y_true, y_prob, threshold=0.35, monthly_revenue=70.0,
        business=BUSINESS.__class__(50.0, 12.0, 0.30),
    )
    high = expected_profit(
        y_true, y_prob, threshold=0.35, monthly_revenue=70.0,
        business=BUSINESS.__class__(50.0, 12.0, 0.35),
    )

    assert high["net_profit"] > low["net_profit"]
    assert high["revenue_kept"] > low["revenue_kept"]
    assert high["offer_spend"] == pytest.approx(low["offer_spend"])


def test_zero_retention_rate_makes_every_offer_a_loss():
    y_true = np.array([1, 1, 0])
    zero = BUSINESS.__class__(50.0, 12.0, 0.0)

    result = expected_profit(
        y_true, np.array([0.9, 0.8, 0.7]), threshold=0.5, monthly_revenue=100.0,
        business=zero,
    )

    assert result["revenue_kept"] == pytest.approx(0.0)
    assert result["net_profit"] == pytest.approx(-3 * 50.0)


def test_budget_and_sensitivity_use_the_same_formula(scores):
    y, p = scores
    rows = profit_at_contact_rates(y, p, monthly_revenue=70.0, rates=(0.10,))
    contacted = int(round(0.10 * len(y)))
    order = np.argsort(-p)
    caught = int(y[order][:contacted].sum())
    revenue_kept = caught * 70.0 * BUSINESS.remaining_months * BUSINESS.retention_success_rate
    assert rows[0]["net_profit"] == pytest.approx(revenue_kept - contacted * BUSINESS.offer_cost)


@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 600)
    p = np.clip(y * 0.35 + rng.normal(0.35, 0.18, 600), 0.001, 0.999)
    return y, p


def test_sensitivity_table_covers_the_three_way_grid(scores):
    y, p = scores
    rows = sensitivity_table(y, p, y, p, monthly_revenue=70.0)

    assert len(rows) == 27
    assert len({(row["offer_cost"], row["remaining_months"], row["retention_rate"])
                for row in rows}) == 27
    assert all(0.05 <= row["threshold"] <= 0.95 for row in rows)
    assert all(0.0 <= row["retention_rate"] <= 1.0 for row in rows)

    base = next(
        row for row in rows
        if row["offer_cost"] == BUSINESS.offer_cost
        and row["remaining_months"] == BUSINESS.remaining_months
        and row["retention_rate"] == pytest.approx(BUSINESS.retention_success_rate)
    )
    same_threshold = expected_profit(y, p, threshold=base["threshold"], monthly_revenue=70.0)
    assert base["net_profit"] == pytest.approx(same_threshold["net_profit"])


def test_expensive_offer_lowers_profit_at_fixed_revenue(scores):
    y, p = scores
    rows = {(row["offer_cost"], row["revenue_factor"], row["retention_rate"]): row
            for row in sensitivity_table(y, p, y, p, monthly_revenue=70.0)}

    cheap = rows[(BUSINESS.offer_cost * 0.5, 1.0, BUSINESS.retention_success_rate)]
    expensive = rows[(BUSINESS.offer_cost * 1.5, 1.0, BUSINESS.retention_success_rate)]
    assert expensive["threshold"] >= cheap["threshold"]
    assert expensive["net_profit"] <= cheap["net_profit"]


def test_better_retention_lifts_profit_in_the_grid(scores):
    y, p = scores
    rows = {(row["retention_rate"], row["offer_factor"], row["revenue_factor"]): row
            for row in sensitivity_table(y, p, y, p, monthly_revenue=70.0)}

    weak = rows[(round(BUSINESS.retention_success_rate * 0.5, 3), 1.0, 1.0)]
    strong = rows[(round(BUSINESS.retention_success_rate * 1.5, 3), 1.0, 1.0)]
    assert strong["net_profit"] > weak["net_profit"]
    assert strong["threshold"] <= weak["threshold"]
