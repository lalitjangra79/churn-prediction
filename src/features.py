"""Feature engineering and the preprocessing pipeline.

The whole transformation is wrapped in scikit-learn transformers so the saved
artifact can take a raw customer record. No statistic is computed outside a
pipeline, which keeps the train/test split free of leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CV_SPLITS, RAW_FEATURES

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlyCharge",
    "ChargeDelta",
    "ServicesCount",
]

BINARY_FEATURES = [
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "IsNewCustomer",
    "HasSupportBundle",
]

CATEGORICAL_FEATURES = [
    "gender",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

ADD_ON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

YES_NO_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]

MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered columns and encode yes/no flags as 0/1.

    The input frame is not modified.
    """
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input column(s): {', '.join(sorted(missing))}")

    out = df.copy()
    tenure = pd.to_numeric(out["tenure"], errors="coerce")
    monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
    total = pd.to_numeric(out["TotalCharges"], errors="coerce")

    # Tenure can be zero, so the divisor is guarded.
    out["AvgMonthlyCharge"] = total / tenure.clip(lower=1)
    out["ChargeDelta"] = monthly - out["AvgMonthlyCharge"]
    out["ServicesCount"] = (out[ADD_ON_SERVICES] == "Yes").sum(axis=1)

    out["IsNewCustomer"] = (tenure <= 6).astype(int)
    out["HasSupportBundle"] = (
        (out["OnlineSecurity"] == "Yes") & (out["TechSupport"] == "Yes")
    ).astype(int)
    out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    for column in YES_NO_COLUMNS:
        out[column] = out[column].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # Keep the raw numeric types clean for the imputer.
    out["tenure"] = tenure
    out["MonthlyCharges"] = monthly
    out["TotalCharges"] = total

    return out


class CustomerFeatureBuilder(BaseEstimator, TransformerMixin):
    """Turn a raw customer frame into the modelling matrix.

    It only adds columns, so it is safe to fit on any fold.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "CustomerFeatureBuilder":  # noqa: N803
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = add_derived_features(X)
        return frame[MODEL_FEATURES]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(MODEL_FEATURES, dtype=object)


def build_preprocessor(*, scale_numeric: bool = True) -> Pipeline:
    """Build the encoding step. ``scale_numeric`` is on for linear models only."""
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("binary", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        [
            ("features", CustomerFeatureBuilder()),
            ("encode", column_transformer),
        ]
    )


def build_model_pipeline(estimator, *, scale_numeric: bool) -> Pipeline:
    """Full pipeline: raw frame in, prediction out."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )


def transform_matrix(pipeline, X) -> tuple[np.ndarray, np.ndarray]:
    """Apply the fitted preprocessing step and return matrix + column names.

    Used by permutation importance and by SHAP, which both work on the encoded
    columns rather than on the raw customer record.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    matrix = preprocessor.transform(X)
    names = np.asarray(preprocessor.get_feature_names_out(), dtype=object)
    return matrix, names


def base_estimator(pipeline):
    """Return the model inside the pipeline, unwrapped from calibration."""
    model = pipeline.named_steps["model"]
    return getattr(model, "estimator", model)


def build_calibrated_pipeline(
    estimator,
    *,
    scale_numeric: bool,
    method: str = "sigmoid",
    cv: int = CV_SPLITS,
) -> Pipeline:
    """Pipeline whose last step is a calibrated wrapper around ``estimator``.

    ``class_weight="balanced"`` pushes the raw scores away from the true churn
    rate. Calibration learns a mapping back to observed frequencies, so a
    probability of 0.3 means that about 30% of such customers churn. The
    wrapper is fitted inside the pipeline, so it never sees the test set.

    ``method`` is ``"sigmoid"`` (Platt scaling, two parameters) or
    ``"isotonic"`` (monotone step function, needs more data).
    """
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError("method must be 'sigmoid' or 'isotonic'")
    calibrated = CalibratedClassifierCV(estimator, method=method, cv=cv)
    return build_model_pipeline(calibrated, scale_numeric=scale_numeric)
