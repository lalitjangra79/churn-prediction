"""SHAP explanations for the churn model.

The saved model is a ``CalibratedClassifierCV`` wrapper. SHAP cannot explain a
wrapper, so this module explains the *base* estimator (for example the logistic
regression) on the **preprocessed** feature matrix. The SHAP values are in
log-odds. Calibration is a monotone link from log-odds to probability, so the
sign and the order of the factors still hold for the calibrated probability.

Two views are produced:

* **global** — mean absolute SHAP value per original feature, for the bar plot;
* **local** — the factors that push one customer up or down, in plain English.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering, no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.features import CATEGORICAL_FEATURES  # noqa: E402

#: Readable names for the raw and engineered features.
FEATURE_LABELS = {
    "tenure": "Customer tenure",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "AvgMonthlyCharge": "Average monthly charge",
    "ChargeDelta": "Current price against the average",
    "ServicesCount": "Number of add-on services",
    "IsNewCustomer": "New customer (6 months or less)",
    "HasSupportBundle": "Security and support bundle",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has a partner",
    "Dependents": "Has dependents",
    "PhoneService": "Has phone service",
    "PaperlessBilling": "Paperless billing",
    "gender": "Gender",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaymentMethod": "Payment method",
}

#: Binary columns where the state (yes / no) is useful next to the name.
YES_NO_FEATURES = ("Partner", "Dependents", "PhoneService", "PaperlessBilling")


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #
def split_encoded_name(name: str) -> tuple[str, str | None]:
    """Split ``Contract_Month-to-month`` into ``("Contract", "Month-to-month")``.

    Plain column names come back as ``(name, None)``.
    """
    for column in CATEGORICAL_FEATURES:
        prefix = f"{column}_"
        if name.startswith(prefix):
            return column, name[len(prefix):]
    return name, None


def _readable(base: str, value: str | None, raw_row: dict | None = None) -> str:
    """Turn a feature (and its category) into a short English phrase."""
    if value is None:
        label = FEATURE_LABELS.get(base, base)
        if base in YES_NO_FEATURES and raw_row is not None:
            state = raw_row.get(base)
            if state in (1, "Yes", True):
                return f"{label}: yes"
            if state in (0, "No", False):
                return f"{label}: no"
        return label

    if base == "Contract":
        return f"{value} contract"
    if base == "InternetService":
        return f"{value} internet"
    if base == "PaymentMethod":
        return f"{value} payment"
    if value == "No internet service":
        return f"{FEATURE_LABELS.get(base, base)}: no internet service"
    return f"{FEATURE_LABELS.get(base, base)}: {value}"


def merge_by_feature(values, feature_names) -> dict[str, float]:
    """Sum one-hot SHAP values back onto their original feature name."""
    merged: dict[str, float] = {}
    for name, value in zip(feature_names, values):
        base, _ = split_encoded_name(str(name))
        merged[base] = merged.get(base, 0.0) + float(value)
    return merged


# --------------------------------------------------------------------------- #
# Explainer
# --------------------------------------------------------------------------- #
class ChurnExplainer:
    """Small wrapper that keeps SHAP tied to the fitted base estimator."""

    def __init__(self, model, background, feature_names):
        self.model = model
        self.background = np.asarray(background, dtype=float)
        self.feature_names = [str(name) for name in feature_names]
        self._explainer = None

    # ------------------------------------------------------------- prepare --
    @property
    def explainer(self):
        """Build the SHAP explainer on first use, then keep it."""
        if self._explainer is None:
            self._explainer = build_explainer(self.model, self.background)
        return self._explainer

    def explain(self, matrix) -> np.ndarray:
        """Signed SHAP values in log-odds, one row per customer."""
        return explain_matrix(self.explainer, matrix)

    @property
    def expected_value(self) -> float:
        """The average model output (log-odds) before any feature effect."""
        value = np.asarray(getattr(self.explainer, "expected_value", 0.0), dtype=float).ravel()
        return float(value[-1]) if value.size else 0.0

    # -------------------------------------------------------------- global --
    def global_importance(self, shap_values, *, top_n: int = 15) -> list[dict]:
        """Mean absolute SHAP value per original feature, sorted."""
        shap_values = np.atleast_2d(np.asarray(shap_values, dtype=float))
        # One-hot columns belong to one feature. Add their absolute values per
        # row first, then average, so a feature is not counted once per level.
        groups: dict[str, list[int]] = {}
        for column, name in enumerate(self.feature_names):
            base, _ = split_encoded_name(name)
            groups.setdefault(base, []).append(column)
        totals = {
            base: float(np.abs(shap_values[:, columns]).sum(axis=1).mean())
            for base, columns in groups.items()
        }
        rows = [
            {
                "feature": base,
                "label": FEATURE_LABELS.get(base, base),
                "mean_abs_shap": value,
            }
            for base, value in totals.items()
        ]
        rows.sort(key=lambda row: row["mean_abs_shap"], reverse=True)
        return rows[:top_n]

    # --------------------------------------------------------------- local --
    def local_factors(
        self,
        shap_row,
        encoded_row=None,
        raw_row: dict | None = None,
        *,
        top_n: int = 5,
    ) -> list[dict]:
        """Top factors for one customer, grouped back to original features."""
        contributions: dict[str, dict] = {}
        for column, name in enumerate(self.feature_names):
            base, value = split_encoded_name(name)
            entry = contributions.setdefault(
                base, {"effect": 0.0, "value": None, "best": -1.0}
            )
            shap_value = float(shap_row[column])
            entry["effect"] += shap_value
            active = encoded_row is None or float(encoded_row[column]) != 0.0
            if active and abs(shap_value) > entry["best"]:
                entry["best"] = abs(shap_value)
                entry["value"] = value

        rows = []
        for base, entry in contributions.items():
            effect = entry["effect"]
            if effect == 0.0:
                continue
            rows.append(
                {
                    "feature": base,
                    "factor": _readable(base, entry["value"], raw_row),
                    "effect": effect,
                    "direction": "raises risk" if effect > 0 else "lowers risk",
                }
            )
        rows.sort(key=lambda row: abs(row["effect"]), reverse=True)
        rows = rows[:top_n]
        for row in rows:
            row["text"] = f"{row['factor']}: {row['direction']}"
        return rows


def build_explainer(model, background):
    """Pick the SHAP explainer that fits the base estimator."""
    import shap

    from sklearn.linear_model import LogisticRegression

    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, background)

    try:
        return shap.TreeExplainer(model)
    except Exception:  # pragma: no cover - only for unusual estimators
        return shap.Explainer(model.predict_proba, background)


def explain_matrix(explainer, matrix) -> np.ndarray:
    """SHAP values as a 2-D array, whatever shape the explainer returns."""
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:  # (rows, features, classes)
        values = values[:, :, -1]
    return values


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot_shap_summary(rows: list[dict], path: Path, *, title: str = "Global SHAP importance") -> Path:
    """Horizontal bar chart of the mean absolute SHAP value per feature."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )
    labels = [row["label"] for row in rows][::-1]
    values = [row["mean_abs_shap"] for row in rows][::-1]

    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rows) + 1.6))
    ax.barh(labels, values, color="#4f46e5")
    ax.set(xlabel="Mean |SHAP| (log-odds)", title=title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
