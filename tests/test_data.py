"""Tests for the data module: schema, reproducibility and cleaning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import RAW_FEATURES, TARGET
from src.data import clean_dataframe, generate_customers, train_test_frames


def test_generator_matches_schema():
    df = generate_customers(n_customers=400, seed=7)
    assert len(df) == 400
    assert set(RAW_FEATURES + [TARGET, "customerID"]).issubset(df.columns)
    assert df["customerID"].is_unique
    assert not df[RAW_FEATURES].isna().any().any()


def test_generator_is_reproducible():
    first = generate_customers(n_customers=200, seed=11)
    second = generate_customers(n_customers=200, seed=11)
    pd.testing.assert_frame_equal(first, second)


def test_churn_rate_is_realistic():
    df = generate_customers(n_customers=3000, seed=3)
    rate = (df[TARGET] == "Yes").mean()
    assert 0.15 < rate < 0.40, f"unexpected churn rate {rate}"


def test_signal_is_present_and_not_trivial():
    """The label must be learnable but not perfectly separable."""
    df = generate_customers(n_customers=3000, seed=5)
    month_to_month = (df["Contract"] == "Month-to-month") & (df[TARGET] == "Yes")
    two_year = (df["Contract"] == "Two year") & (df[TARGET] == "Yes")
    assert month_to_month.mean() > two_year.mean()
    assert 0.2 < (df[TARGET] == "Yes").mean() < 0.35


def test_clean_handles_blank_total_charges():
    df = generate_customers(n_customers=60, seed=2)
    df["TotalCharges"] = df["TotalCharges"].astype(str)
    df.loc[df.index[:5], "TotalCharges"] = " "
    df.columns = [f" {c} " for c in df.columns]

    cleaned = clean_dataframe(df)

    assert cleaned["TotalCharges"].dtype.kind == "f"
    assert not cleaned["TotalCharges"].isna().any()
    assert cleaned["tenure"].dtype.kind in "iu"


def test_clean_rejects_missing_columns():
    df = generate_customers(n_customers=60, seed=2).drop(columns=["Contract"])
    with pytest.raises(ValueError, match="Missing required column"):
        clean_dataframe(df)


def test_split_is_stratified_and_disjoint():
    df = generate_customers(n_customers=1000, seed=13)
    X_train, X_test, y_train, y_test = train_test_frames(df, test_size=0.25, seed=13)

    assert len(X_train) + len(X_test) == len(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.03
    assert y_train.isna().sum() == 0
    assert TARGET not in X_train.columns
    assert set(y_train.unique()) == {0, 1}
