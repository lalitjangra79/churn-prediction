"""Central configuration: paths, schema constants and business assumptions.

Every other module reads its settings from here so that experiments stay
reproducible and the model card has a single source of truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

DATA_PATH = DATA_DIR / "customers.csv"
MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
COMPARISON_PATH = REPORT_DIR / "model_comparison.csv"
SENSITIVITY_PATH = REPORT_DIR / "sensitivity.csv"
SEGMENTS_PATH = REPORT_DIR / "segments.csv"


def ensure_directories() -> None:
    """Create every output directory used by the project."""
    for directory in (DATA_DIR, ARTIFACT_DIR, REPORT_DIR, FIGURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
TARGET = "Churn"
ID_COLUMN = "customerID"
POSITIVE_LABEL = "Yes"

#: Full input schema of one customer record (no target, no id).
RAW_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

# --------------------------------------------------------------------------- #
# Experiment settings
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 5

#: The target is imbalanced (~26% churn), so PR-AUC is the main selection metric.
PRIMARY_METRIC = "pr_auc"
SECONDARY_METRIC = "roc_auc"


# --------------------------------------------------------------------------- #
# Business assumptions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BusinessAssumptions:
    """Assumptions used to turn probabilities into a money decision.

    They are deliberately explicit: a reviewer can change one number and see
    how the chosen threshold moves.
    """

    #: Cost of one retention offer (discount, call-centre time, ...).
    offer_cost: float = 50.0
    #: Months of revenue that are lost when a customer churns.
    remaining_months: float = 12.0
    #: Share of contacted churners who accept the offer and stay.
    #: Only 35 of every 100 contacted churners are saved, so a campaign that
    #: contacts everyone also pays for 65 offers that change nothing.
    retention_success_rate: float = 0.35

    def saved_revenue(self, monthly_revenue: float) -> float:
        """Revenue kept when a churner accepts the retention offer."""
        return monthly_revenue * self.remaining_months * self.retention_success_rate

    def to_dict(self) -> dict:
        return asdict(self)


BUSINESS = BusinessAssumptions()

#: Risk bands used by the app and the batch scoring output.
RISK_BANDS = ("Low", "Medium", "High")

#: Risk bands are quantiles of the calibrated churn probability, so the band
#: sizes stay fixed when the churn rate or the model changes: the top 10% of
#: customers are "High" and the next 20% are "Medium".
RISK_BAND_QUANTILES = {"high": 0.90, "medium": 0.70}

#: +/-50% sweep used by the business sensitivity table.
SENSITIVITY_FACTORS = (0.5, 1.0, 1.5)

#: Contact shares reported in the budget view.
CONTACT_RATE_REPORT_POINTS = (0.10, 0.20, 0.30)

#: Rows of the hold-out set used for SHAP (a sample keeps training fast).
SHAP_SAMPLE_SIZE = 500
#: Global SHAP bar plot: how many features to show.
SHAP_TOP_FEATURES = 15
#: Single-customer tab: how many factors to show.
SHAP_LOCAL_FACTORS = 5
