"""Tests for feature engineering and the preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data import generate_customers
from src.features import (
    MODEL_FEATURES,
    CustomerFeatureBuilder,
    add_derived_features,
    build_model_pipeline,
)


@pytest.fixture(scope="module")
def sample():
    return generate_customers(n_customers=300, seed=21).drop(columns=["Churn", "customerID"])


def test_derived_features(sample):
    built = add_derived_features(sample)

    assert {"AvgMonthlyCharge", "ChargeDelta", "ServicesCount",
            "IsNewCustomer", "HasSupportBundle"}.issubset(built.columns)
    assert built["ServicesCount"].between(0, 6).all()
    assert built["Partner"].isin([0, 1]).all()
    assert built["PhoneService"].isin([0, 1]).all()
    # Average charge must never divide by zero on new customers.
    assert np.isfinite(built["AvgMonthlyCharge"]).all()


def test_derived_features_do_not_mutate_input(sample):
    before = sample.copy()
    add_derived_features(sample)
    pd.testing.assert_frame_equal(before, sample)


def test_builder_selects_model_columns(sample):
    built = CustomerFeatureBuilder().fit_transform(sample)
    assert list(built.columns) == MODEL_FEATURES


def test_builder_rejects_missing_columns(sample):
    with pytest.raises(ValueError, match="Missing input column"):
        add_derived_features(sample.drop(columns=["InternetService"]))


def test_preprocessor_shape_and_unknown_category(sample):
    pipeline = build_model_pipeline(LogisticRegression(max_iter=500), scale_numeric=True)
    matrix = pipeline.named_steps["preprocessor"].fit_transform(sample, pd.Series([0] * len(sample)))

    assert matrix.shape[0] == len(sample)
    assert matrix.shape[1] > len(MODEL_FEATURES), "categorical columns should be encoded"
    assert np.isfinite(matrix).all()

    unseen = sample.head(3).copy()
    unseen["Contract"] = "Lifetime"  # not in the training data
    transformed = pipeline.named_steps["preprocessor"].transform(unseen)
    assert transformed.shape[1] == matrix.shape[1]
