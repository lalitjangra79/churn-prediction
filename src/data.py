"""Dataset creation and loading.

The public Telco churn dataset cannot be committed to a repository, so this
module ships a *simulated* but realistic dataset with the same schema. The
simulator writes a CSV once, and every later step reads that file, so all
reported numbers come from one fixed dataset.

To use the real data instead, put ``WA_Fn-UseC_-Telco-Customer-Churn.csv`` (or
``telco_churn.csv``) in ``data/raw/`` and point the loader at it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    ID_COLUMN,
    POSITIVE_LABEL,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_FEATURES,
    TARGET,
)

#: Files checked in this order. A real dataset always wins over the simulated
#: cache (``customers.csv``), which this project writes on a first run.
KNOWN_RAW_FILENAMES = (
    "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "telco_churn.csv",
    "customers.csv",
)

ADD_ON_SERVICES = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

CATEGORICAL_CHOICES = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _intercept_for_rate(logit_signal: np.ndarray, target_rate: float) -> float:
    """Bisection so the average churn probability equals ``target_rate``."""
    low, high = -10.0, 10.0
    for _ in range(80):
        mid = (low + high) / 2.0
        if _sigmoid(mid + logit_signal).mean() < target_rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def generate_customers(
    n_customers: int = 7043,
    seed: int = RANDOM_STATE,
    churn_rate: float = 0.265,
) -> pd.DataFrame:
    """Simulate ``n_customers`` subscription customers with realistic churn.

    Relationships that the model should learn:

    * month-to-month contracts churn more than fixed-term contracts;
    * long tenure lowers churn;
    * fibre customers with no support add-ons churn more;
    * higher monthly charges raise churn a little.

    Label noise is added on purpose, so the achievable ROC-AUC stays around
    0.80 instead of an unrealistic 0.99.
    """
    if n_customers < 10:
        raise ValueError("n_customers must be at least 10")
    rng = np.random.default_rng(seed)
    n = n_customers

    # Tenure is bimodal in the real data: many new and many loyal customers.
    is_new = rng.random(n) < 0.5
    tenure = np.where(is_new, rng.integers(0, 13, n), rng.integers(12, 73, n))

    # Short-tenure customers are mostly on rolling contracts.
    p_month_to_month = np.clip(0.88 - 0.011 * tenure, 0.15, 0.9)
    draw = rng.random(n)
    contract = np.where(
        draw < p_month_to_month,
        "Month-to-month",
        np.where(draw < p_month_to_month + (1 - p_month_to_month) * 0.55, "One year", "Two year"),
    )

    internet = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.34, 0.44, 0.22])
    has_internet = internet != "No"

    df = pd.DataFrame(
        {
            ID_COLUMN: [
                f"{cid:04d}-{rng.integers(0, 0xFFFF):04X}" for cid in range(n)
            ],
            "gender": rng.choice(["Female", "Male"], size=n),
            "SeniorCitizen": (rng.random(n) < 0.16).astype(int),
            "Partner": np.where(rng.random(n) < 0.48, "Yes", "No"),
            "Dependents": np.where(rng.random(n) < 0.30, "Yes", "No"),
            "tenure": tenure.astype(int),
            "PhoneService": np.where(rng.random(n) < 0.90, "Yes", "No"),
            "InternetService": internet,
            "Contract": contract,
            "PaperlessBilling": np.where(rng.random(n) < 0.59, "Yes", "No"),
            "PaymentMethod": rng.choice(
                CATEGORICAL_CHOICES["PaymentMethod"],
                size=n,
                p=[0.34, 0.23, 0.22, 0.21],
            ),
        }
    )

    phone = df["PhoneService"].to_numpy()
    df["MultipleLines"] = np.where(
        phone == "No",
        "No phone service",
        np.where(rng.random(n) < 0.42, "Yes", "No"),
    )

    # Add-on services only exist for internet customers.
    bundle_probability = {"No": 0.0, "DSL": 0.38, "Fiber optic": 0.30}
    for service in ADD_ON_SERVICES:
        p_yes = np.array([bundle_probability[i] for i in internet])
        yes = rng.random(n) < p_yes
        df[service] = np.where(
            has_internet,
            np.where(yes, "Yes", "No"),
            "No internet service",
        )

    add_on_count = (df[list(ADD_ON_SERVICES)] == "Yes").sum(axis=1).to_numpy()
    base_charge = np.where(
        internet == "Fiber optic", 69.0, np.where(internet == "DSL", 45.0, 21.0)
    )
    monthly = base_charge + 5.0 * add_on_count + 3.0 * (phone == "Yes") + rng.normal(0, 4, n)
    monthly = np.clip(np.round(monthly, 2), 18.0, 125.0)

    # In the public dataset total charges are exactly monthly charges x tenure.
    total = np.clip(np.round(monthly * tenure, 2), 0.0, None)

    df["MonthlyCharges"] = monthly
    df["TotalCharges"] = total

    # ---- churn signal (logit scale) ------------------------------------- #
    support = (
        (df["TechSupport"] == "Yes").astype(float)
        + (df["OnlineSecurity"] == "Yes").astype(float)
    ).to_numpy()

    is_month_to_month = (contract == "Month-to-month")
    signal = (
        1.70 * is_month_to_month
        + 0.50 * (contract == "One year")
        - 0.045 * tenure
        + 0.80 * (internet == "Fiber optic")
        + 0.25 * (internet == "No")
        + 0.008 * (monthly - monthly.mean())
        + 0.30 * (df["PaperlessBilling"] == "Yes")
        + 0.35 * (df["PaymentMethod"] == "Electronic check")
        - 1.00 * support
        - 0.40 * (df["Partner"] == "Yes")
        - 0.35 * (df["Dependents"] == "Yes")
        + 0.35 * df["SeniorCitizen"]
        + 1.10 * (is_month_to_month & (tenure <= 6))
        + rng.normal(0, 0.70, n)
    )
    signal = np.asarray(signal, dtype=float)

    intercept = _intercept_for_rate(signal, churn_rate)
    churn_probability = _sigmoid(intercept + signal)
    churn = rng.random(n) < churn_probability
    df[TARGET] = np.where(churn, POSITIVE_LABEL, "No")

    return df[[ID_COLUMN] + RAW_FEATURES + [TARGET]]


# --------------------------------------------------------------------------- #
# Loading and cleaning
# --------------------------------------------------------------------------- #
def _find_existing_file() -> tuple[bool, str]:
    for name in KNOWN_RAW_FILENAMES:
        candidate = PROJECT_ROOT / "data" / "raw" / name
        if candidate.exists():
            return True, str(candidate)
    return False, ""


def resolve_data_path(path: str | None = None) -> str | None:
    """Return the CSV that training will read, or ``None`` if none exists.

    Used by the training script so the report records the real source file.
    """
    if path is not None:
        return path
    exists, found = _find_existing_file()
    return found if exists else None


def clean_dataframe(df: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    """Validate and normalise a raw churn table.

    Handles the two quirks of the public dataset: total charges stored as text
    with blanks, and extra whitespace in column names.
    """
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    required = list(RAW_FEATURES) + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")

    if ID_COLUMN not in out.columns:
        out[ID_COLUMN] = [f"row-{i}" for i in range(len(out))]

    # "TotalCharges" is text in the source file; blanks belong to new customers.
    out["TotalCharges"] = pd.to_numeric(
        out["TotalCharges"].astype(str).str.strip().replace({"": np.nan}), errors="coerce"
    )
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce")

    rows_before = len(out)
    out = out.dropna(subset=["tenure", "MonthlyCharges"])
    out["TotalCharges"] = out["TotalCharges"].fillna(
        out["MonthlyCharges"] * out["tenure"].clip(lower=0)
    )
    out["tenure"] = out["tenure"].astype(int)
    if len(out) != rows_before:
        print(f"[data] dropped {rows_before - len(out)} row(s) without tenure or monthly charge")

    if require_target:
        out[TARGET] = out[TARGET].astype(str).str.strip()
        unknown = set(out[TARGET].unique()) - {"Yes", "No"}
        if unknown:
            raise ValueError(f"Unexpected values in {TARGET}: {sorted(unknown)}")
        out = out.drop_duplicates(subset=[ID_COLUMN, *RAW_FEATURES])

    return out.reset_index(drop=True)


def load_dataframe(
    path: str | None = None,
    *,
    require_target: bool = True,
) -> pd.DataFrame:
    """Load a churn CSV, or simulate and cache one when nothing exists."""
    from src.config import ensure_directories  # local import avoids a cycle

    ensure_directories()

    if path is None:
        path = resolve_data_path()

    if path is not None:
        print(f"[data] loading {path}")
        frame = pd.read_csv(path)
    else:
        print(f"[data] no CSV found, simulating dataset -> {DATA_PATH}")
        frame = generate_customers()
        frame.to_csv(DATA_PATH, index=False)

    return clean_dataframe(frame, require_target=require_target)


def train_test_frames(
    df: pd.DataFrame, *, test_size: float, seed: int, target: str = TARGET
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified split that keeps the churn rate equal in both parts."""
    from sklearn.model_selection import train_test_split

    y = (df[target] == POSITIVE_LABEL).astype(int)
    features = df.drop(columns=[target])
    return train_test_split(
        features, y, test_size=test_size, random_state=seed, stratify=y
    )
