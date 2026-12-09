"""Scoring API used by the app and the command line.

Example
-------
>>> from src.predict import ChurnPredictor
>>> predictor = ChurnPredictor.load()
>>> predictor.predict_frame(customers)[["customerID", "churn_probability"]]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH, RAW_FEATURES, RISK_BANDS, SHAP_LOCAL_FACTORS
from src.features import transform_matrix


class ModelNotTrainedError(FileNotFoundError):
    """Raised when the artifact is missing."""


class ChurnPredictor:
    """Thin wrapper around the saved pipeline and its decision threshold."""

    def __init__(
        self,
        pipeline,
        threshold: float,
        metadata: dict | None = None,
        band_cutoffs: tuple[float, float] | None = None,
        explainer=None,
    ):
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.metadata = metadata or {}
        # SHAP explainer for the base estimator, saved with the model.
        self.explainer = explainer
        # Bands are quantiles of the calibrated probability, learned in training.
        # Without them, fall back to the old threshold-based split.
        self.band_cutoffs = (
            tuple(float(value) for value in band_cutoffs)
            if band_cutoffs is not None
            else (0.6 * self.threshold, self.threshold)
        )

    # ---------------------------------------------------------------- load --
    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> "ChurnPredictor":
        path = Path(path)
        if not path.exists():
            raise ModelNotTrainedError(
                f"No model at {path}. Train it first: python -m src.train"
            )
        artifact = joblib.load(path)
        cutoffs = artifact.get("band_cutoffs")
        if cutoffs is None:
            cutoffs = (artifact.get("metadata") or {}).get("risk_bands", {}).get("cutoffs")
        return cls(
            artifact["pipeline"],
            artifact["threshold"],
            artifact.get("metadata"),
            band_cutoffs=cutoffs,
            explainer=artifact.get("explainer"),
        )

    # ------------------------------------------------------------- explain --
    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "model"))

    @property
    def calibration_method(self) -> str:
        return str(self.metadata.get("calibration", {}).get("method", "none"))

    def risk_band(self, probability: float) -> str:
        """Three bands cut at the saved quantiles, not at fixed 0.3/0.6 values."""
        medium, high = self.band_cutoffs
        if probability >= high:
            return RISK_BANDS[2]
        if probability >= medium:
            return RISK_BANDS[1]
        return RISK_BANDS[0]

    def recommend(self, probability: float) -> str:
        band = self.risk_band(probability)
        if band == "High":
            return "Contact now: offer the retention discount."
        if band == "Medium":
            return "Monitor: add to the next nurture campaign."
        return "No action: low churn risk."

    # -------------------------------------------------------------- explain --
    @property
    def can_explain(self) -> bool:
        return self.explainer is not None

    def explain_one(self, customer: dict, top_n: int = SHAP_LOCAL_FACTORS) -> dict:
        """Top factors that push one customer up or down, in plain English.

        The values come from the base model's log-odds. Calibration is monotone,
        so "raises risk" is also true for the calibrated probability.
        """
        if self.explainer is None:
            raise ValueError(
                "No SHAP explainer in the artifact. Retrain: python -m src.train"
            )
        frame = pd.DataFrame([customer])
        matrix, _ = transform_matrix(self.pipeline, frame)
        shap_values = self.explainer.explain(matrix)[0]
        factors = self.explainer.local_factors(
            shap_values, matrix[0], customer, top_n=top_n
        )
        log_odds = self.explainer.expected_value + float(np.sum(shap_values))
        return {
            "factors": factors,
            "log_odds": log_odds,
            "base_log_odds": self.explainer.expected_value,
        }

    # ------------------------------------------------------------- predict --
    def predict_frame(self, customers: pd.DataFrame) -> pd.DataFrame:
        """Score many customers. Extra columns such as ``customerID`` are kept."""
        missing = [column for column in RAW_FEATURES if column not in customers.columns]
        if missing:
            raise ValueError(f"Missing input column(s): {', '.join(sorted(missing))}")
        if customers.empty:
            raise ValueError("Input frame is empty")

        probability = self.pipeline.predict_proba(customers)[:, 1]
        output = customers.copy()
        output["churn_probability"] = np.round(probability, 4)
        output["churn_prediction"] = np.where(
            probability >= self.threshold, "Yes", "No"
        )
        output["risk_band"] = [self.risk_band(p) for p in probability]
        output["recommended_action"] = [self.recommend(p) for p in probability]
        return output

    def predict_one(self, customer: dict) -> dict:
        """Score a single customer record given as a dictionary."""
        frame = pd.DataFrame([customer])
        scored = self.predict_frame(frame).iloc[0]
        return {
            "churn_probability": float(scored["churn_probability"]),
            "churn_prediction": str(scored["churn_prediction"]),
            "risk_band": str(scored["risk_band"]),
            "recommended_action": str(scored["recommended_action"]),
            "threshold": self.threshold,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score customers with the churn model.")
    parser.add_argument("--input", required=True, help="CSV with raw customer columns")
    parser.add_argument("--output", default=None, help="where to write scored CSV")
    parser.add_argument("--model", default=str(MODEL_PATH), help="artifact path")
    args = parser.parse_args(argv)

    predictor = ChurnPredictor.load(args.model)
    customers = pd.read_csv(args.input)
    scored = predictor.predict_frame(customers)

    output_path = Path(args.output or Path(args.input).with_name("churn_scores.csv"))
    scored.to_csv(output_path, index=False)

    high = int((scored["risk_band"] == "High").sum())
    print(f"[predict] model={predictor.model_name} threshold={predictor.threshold:.2f}")
    print(f"[predict] SHAP explainer available: {predictor.can_explain}")
    print(
        f"[predict] bands: high >= {predictor.band_cutoffs[1]:.2f}, "
        f"medium >= {predictor.band_cutoffs[0]:.2f} (top 10% / next 20%)"
    )
    print(f"[predict] {len(scored):,} customers scored, {high:,} flagged high risk")
    print(f"[predict] written -> {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
