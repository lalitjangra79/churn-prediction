"""Metrics, plots and the business-value calculation.

All figures are written as PNG files, so the repository stays small and the
README can show the same pictures the training run produced.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering, no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (  # noqa: E402
    BUSINESS,
    CONTACT_RATE_REPORT_POINTS,
    RISK_BAND_QUANTILES,
    RISK_BANDS,
    SENSITIVITY_FACTORS,
)

PLOT_STYLE = {
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
}


def _apply_style() -> None:
    plt.rcParams.update(PLOT_STYLE)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def classification_metrics(
    y_true, y_prob, *, threshold: float = 0.5, monthly_revenue: float | None = None
) -> dict:
    """Probabilistic and threshold metrics in one dictionary."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "base_rate": float(y_true.mean()),
    }
    if monthly_revenue is not None:
        profit = expected_profit(y_true, y_prob, threshold=threshold, monthly_revenue=monthly_revenue)
        metrics.update({f"profit_{key}": value for key, value in profit.items()})
    return metrics


# --------------------------------------------------------------------------- #
# Business value
# --------------------------------------------------------------------------- #
def expected_profit(
    y_true, y_prob, *, threshold: float, monthly_revenue: float, business=BUSINESS
) -> dict:
    """Net campaign profit compared with doing nothing.

    The formula, term by term::

        monthly_revenue   average revenue of one customer per month
        remaining_months  months of revenue a saved customer keeps paying
        success_rate      share of contacted churners who accept and stay
        offer_cost        cost of one offer, paid to every contacted customer

        revenue_kept = tp * monthly_revenue * remaining_months * success_rate
        offer_spend  = (tp + fp) * offer_cost
        net_profit   = revenue_kept - offer_spend

    * true positive: a real churner. The revenue is kept only with probability
      ``success_rate``, so the expected revenue is the full value times that
      rate. The offer is always paid.
    * false positive: a customer who stays anyway. The offer is paid and no
      revenue is added, because that customer would have paid without a campaign.
    * false negative: nobody contacts the customer. No cost, but the revenue is
      lost. That loss is the baseline, so it is 0 here and the campaign only
      has to beat 0.

    A higher ``success_rate`` therefore always raises the profit: more of the
    contacted churners are saved for the same offer cost.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())

    revenue_kept = (
        tp * monthly_revenue * business.remaining_months * business.retention_success_rate
    )
    offer_spend = (tp + fp) * business.offer_cost
    net = revenue_kept - offer_spend
    contacted = tp + fp
    return {
        "net_profit": float(net),
        "revenue_kept": float(revenue_kept),
        "offer_spend": float(offer_spend),
        "contacted": int(contacted),
        "saved_customers": float(tp * business.retention_success_rate),
        "profit_per_contact": float(net / contacted) if contacted else 0.0,
    }


def threshold_curve(
    y_true, y_prob, *, monthly_revenue: float, business=BUSINESS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return thresholds, net profit and F1 for each threshold."""
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    profits, f1s = [], []
    for threshold in thresholds:
        profits.append(
            expected_profit(
                y_true, y_prob, threshold=threshold, monthly_revenue=monthly_revenue,
                business=business,
            )["net_profit"]
        )
        f1s.append(
            f1_score(y_true, (np.asarray(y_prob) >= threshold).astype(int), zero_division=0)
        )
    return thresholds, np.asarray(profits), np.asarray(f1s)


def best_threshold_by_profit(
    y_true, y_prob, *, monthly_revenue: float, business=BUSINESS
) -> tuple[float, float]:
    """Threshold that maximises net profit on the given (out-of-fold) data."""
    thresholds, profits, _ = threshold_curve(
        y_true, y_prob, monthly_revenue=monthly_revenue, business=business
    )
    best_index = int(np.argmax(profits))
    return float(thresholds[best_index]), float(profits[best_index])


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def calibration_report(y_true, y_prob) -> dict:
    """Brier score of the model against the naive "always the base rate" guess.

    A model that outputs the base rate for every customer gets exactly
    ``base_rate * (1 - base_rate)``. The skill score says how much of that
    error the model removes: 0 is no better than the naive guess, 1 is perfect.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    base_rate = float(y_true.mean())
    brier = float(brier_score_loss(y_true, y_prob))
    naive = float(np.mean((y_true - base_rate) ** 2))
    return {
        "brier_score": brier,
        "brier_naive": naive,
        "brier_skill_score": float(1.0 - brier / naive) if naive else 0.0,
        "base_rate": base_rate,
        "mean_predicted_probability": float(y_prob.mean()),
    }


# --------------------------------------------------------------------------- #
# Risk bands
# --------------------------------------------------------------------------- #
def band_cutoffs(y_prob) -> tuple[float, float]:
    """Quantile cut-offs ``(medium_start, high_start)`` for the risk bands.

    Computed on reference probabilities (out-of-fold) and stored with the
    model, so every future customer is banded on the same scale.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    medium = float(np.quantile(y_prob, RISK_BAND_QUANTILES["medium"]))
    high = float(np.quantile(y_prob, RISK_BAND_QUANTILES["high"]))
    return medium, high


def assign_bands(y_prob, cutoffs) -> np.ndarray:
    """Map probabilities to ``Low`` / ``Medium`` / ``High``."""
    medium, high = float(cutoffs[0]), float(cutoffs[1])
    y_prob = np.asarray(y_prob, dtype=float)
    return np.where(y_prob >= high, RISK_BANDS[2],
                    np.where(y_prob >= medium, RISK_BANDS[1], RISK_BANDS[0]))


def risk_band_table(y_true, y_prob, cutoffs) -> list[dict]:
    """Share of customers and the real churn rate inside each band."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bands = assign_bands(y_prob, cutoffs)
    rows = []
    for name in RISK_BANDS:
        mask = bands == name
        count = int(mask.sum())
        rows.append(
            {
                "band": name,
                "customers": count,
                "share": float(count / len(y_true)) if len(y_true) else 0.0,
                "churn_rate": float(y_true[mask].mean()) if count else 0.0,
                "mean_probability": float(y_prob[mask].mean()) if count else 0.0,
                "probability_from": float(y_prob[mask].min()) if count else 0.0,
                "probability_to": float(y_prob[mask].max()) if count else 0.0,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Budget view: profit per share of customers contacted
# --------------------------------------------------------------------------- #
def _profit_curve_arrays(y_true, y_prob, *, monthly_revenue: float, business=BUSINESS):
    """Cumulative net profit when the top ``k`` customers are contacted."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    order = np.argsort(-y_prob, kind="stable")
    y_sorted = y_true[order]

    value_per_save = business.saved_revenue(monthly_revenue) - business.offer_cost
    contacted = np.arange(1, len(y_sorted) + 1)
    true_positives = np.cumsum(y_sorted)
    false_positives = contacted - true_positives
    net = true_positives * value_per_save - false_positives * business.offer_cost
    return contacted / max(len(y_sorted), 1), net, true_positives


def profit_at_contact_rates(
    y_true,
    y_prob,
    *,
    monthly_revenue: float,
    rates=CONTACT_RATE_REPORT_POINTS,
    business=BUSINESS,
) -> list[dict]:
    """Net profit when the campaign contacts the top ``rate`` of customers."""
    y_true = np.asarray(y_true).astype(int)
    _, profit_curve, tp_curve = _profit_curve_arrays(
        y_true, y_prob, monthly_revenue=monthly_revenue, business=business
    )
    n = len(y_true)
    rows = []
    for rate in rates:
        contacted = max(1, int(round(rate * n)))
        index = min(contacted, len(profit_curve)) - 1
        net = float(profit_curve[index])
        caught = int(tp_curve[index])
        rows.append(
            {
                "contact_rate": float(rate),
                "contacted": int(contacted),
                "churners_caught": caught,
                "precision": float(caught / contacted),
                "recall": float(caught / max(int(y_true.sum()), 1)),
                "net_profit": net,
                "profit_per_contact": float(net / contacted),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Sensitivity: offer cost and saved revenue +/-50%
# --------------------------------------------------------------------------- #
def sensitivity_table(
    y_oof,
    p_oof,
    y_test,
    p_test,
    *,
    monthly_revenue: float,
    business=BUSINESS,
    factors=SENSITIVITY_FACTORS,
) -> list[dict]:
    """Re-pick the threshold and re-measure profit for each cost scenario.

    Offer cost, saved revenue and the retention success rate each move by
    +/-50%, which gives a 3 x 3 x 3 grid. The threshold always comes from
    out-of-fold data, the profit from the hold-out set, so the table is not
    tuned on the numbers it reports.
    """
    rows = []
    for retention_factor in factors:
        for offer_factor in factors:
            for revenue_factor in factors:
                scenario = replace(
                    business,
                    offer_cost=business.offer_cost * offer_factor,
                    remaining_months=business.remaining_months * revenue_factor,
                    # A success rate stays a probability, so it is capped at 1.
                    retention_success_rate=min(
                        1.0, business.retention_success_rate * retention_factor
                    ),
                )
                threshold, _ = best_threshold_by_profit(
                    y_oof, p_oof, monthly_revenue=monthly_revenue, business=scenario
                )
                result = expected_profit(
                    y_test, p_test, threshold=threshold,
                    monthly_revenue=monthly_revenue, business=scenario,
                )
                rows.append(
                    {
                        "offer_cost": round(scenario.offer_cost, 2),
                        "remaining_months": round(scenario.remaining_months, 1),
                        "retention_rate": round(scenario.retention_success_rate, 3),
                        "offer_factor": offer_factor,
                        "revenue_factor": revenue_factor,
                        "retention_factor": retention_factor,
                        "threshold": threshold,
                        "contacted": result["contacted"],
                        "net_profit": result["net_profit"],
                        "profit_per_contact": result["profit_per_contact"],
                    }
                )
    return rows


# --------------------------------------------------------------------------- #
# Segments
# --------------------------------------------------------------------------- #
TENURE_GROUPS = (
    (0, 6, "New (0-6 months)"),
    (7, 24, "Developing (7-24 months)"),
    (25, 10_000, "Loyal (25+ months)"),
)

SEGMENT_ACTIONS = {
    ("Month-to-month", "New (0-6 months)"):
        "Offer a 12-month contract with a discount in the first weeks.",
    ("Month-to-month", "Developing (7-24 months)"):
        "Call first: bundle tech support with a small discount.",
    ("Month-to-month", "Loyal (25+ months)"):
        "Price check only: they stay, so a big offer wastes money.",
    ("One year", "New (0-6 months)"):
        "Send a welcome add-on offer, no discount needed.",
    ("One year", "Developing (7-24 months)"):
        "Upsell an add-on and confirm the renewal date.",
    ("One year", "Loyal (25+ months)"):
        "Keep on standard service; review at renewal.",
    ("Two year", "New (0-6 months)"):
        "No campaign: the contract already protects revenue.",
    ("Two year", "Developing (7-24 months)"):
        "No campaign: monitor service quality only.",
    ("Two year", "Loyal (25+ months)"):
        "No campaign: use them for referral and review asks.",
}


def tenure_group(tenure) -> str:
    """Map a tenure in months to one of three groups."""
    value = float(tenure)
    for low, high, label in TENURE_GROUPS:
        if low <= value <= high:
            return label
    return TENURE_GROUPS[-1][2]


def segment_table(customers, y_true, y_prob) -> list[dict]:
    """Churn rate and one recommended action per contract x tenure segment."""
    import pandas as pd

    frame = pd.DataFrame(
        {
            "contract": pd.Series(customers["Contract"]).astype(str).to_numpy(),
            "group": [tenure_group(t) for t in pd.Series(customers["tenure"]).to_numpy()],
            "y": np.asarray(y_true).astype(int),
            "p": np.asarray(y_prob, dtype=float),
        }
    )
    group_order = {label: index for index, (_, _, label) in enumerate(TENURE_GROUPS)}
    contract_order = {"Month-to-month": 0, "One year": 1, "Two year": 2}

    rows = []
    for (contract, group), part in frame.groupby(["contract", "group"]):
        rows.append(
            {
                "contract": contract,
                "tenure_group": group,
                "customers": int(len(part)),
                "share": float(len(part) / len(frame)),
                "churn_rate": float(part["y"].mean()),
                "mean_probability": float(part["p"].mean()),
                "recommended_action": SEGMENT_ACTIONS.get(
                    (contract, group), "Review this segment manually."
                ),
                "_contract_order": contract_order.get(contract, 9),
                "_group_order": group_order.get(group, 9),
            }
        )
    rows.sort(key=lambda row: (row["_contract_order"], row["_group_order"]))
    for row in rows:
        row.pop("_contract_order")
        row.pop("_group_order")
    return rows


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_and_pr(y_true, y_prob, path: Path) -> Path:
    _apply_style()
    y_true = np.asarray(y_true).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(fpr, tpr, color="#2563eb", lw=2, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, color="#059669", lw=2,
                 label=f"AP = {average_precision_score(y_true, y_prob):.3f}")
    axes[1].axhline(y_true.mean(), ls="--", color="grey", lw=1, label="Baseline")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    axes[1].legend(loc="upper right")

    return _save(fig, path)


def plot_confusion(y_true, y_pred, path: Path) -> Path:
    _apply_style()
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    image = ax.imshow(matrix, cmap="Blues")
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, f"{value:,}", ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "#111827", fontsize=12)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"],
        xlabel="Predicted", ylabel="Actual", title="Confusion matrix",
    )
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8)
    return _save(fig, path)


def plot_threshold_profit(y_true, y_prob, path: Path, *, monthly_revenue: float,
                          chosen_threshold: float | None = None) -> Path:
    _apply_style()
    thresholds, profits, f1s = threshold_curve(y_true, y_prob, monthly_revenue=monthly_revenue)
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(thresholds, profits, color="#b91c1c", lw=2, label="Net profit")
    ax.set(xlabel="Decision threshold", ylabel="Net profit", title="Profit by decision threshold")
    ax2 = ax.twinx()
    ax2.plot(thresholds, f1s, color="#6b7280", lw=1.4, ls="--", label="F1 score")
    ax2.set_ylabel("F1 score", color="#6b7280")
    ax2.grid(False)
    if chosen_threshold is not None:
        ax.axvline(chosen_threshold, color="#111827", ls=":", lw=1.5)
        ax.annotate(f"chosen = {chosen_threshold:.2f}",
                    xy=(chosen_threshold, np.max(profits)), xytext=(-70, -34),
                    textcoords="offset points", fontsize=9,
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                          "edgecolor": "#d1d5db"})
    ax.set_ylim(bottom=min(0, profits.min() * 1.15))
    return _save(fig, path)


def plot_calibration(y_true, y_prob, path: Path, *, n_bins: int = 10) -> Path:
    """Reliability curve: predicted probability against observed churn rate."""
    _apply_style()
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    observed, predicted = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    report = calibration_report(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Perfect calibration")
    ax.plot(predicted, observed, marker="o", color="#7c3aed", lw=2, label="Model")
    ax.axhline(report["base_rate"], ls=":", color="#111827", lw=1.2,
               label=f"Base rate {report['base_rate']:.1%}")
    ax.set(
        xlabel="Predicted churn probability", ylabel="Observed churn rate",
        title="Calibration curve (hold-out)",
        xlim=(0, 1), ylim=(0, 1),
    )
    ax.legend(loc="upper left", fontsize=9)
    ax.text(
        0.98, 0.04,
        f"Brier {report['brier_score']:.3f} vs naive {report['brier_naive']:.3f}",
        transform=ax.transAxes, ha="right", fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#d1d5db"},
    )
    return _save(fig, path)


def plot_profit_vs_budget(y_true, y_prob, path: Path, *, monthly_revenue: float,
                          business=BUSINESS, marker_rates=CONTACT_RATE_REPORT_POINTS) -> Path:
    """Net profit against the share of the base the campaign contacts."""
    _apply_style()
    rates, profits, _ = _profit_curve_arrays(
        y_true, y_prob, monthly_revenue=monthly_revenue, business=business
    )
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(rates * 100, profits, color="#1d4ed8", lw=2, label="Net profit")
    ax.axhline(0, color="grey", lw=1)
    for rate in marker_rates:
        index = min(len(profits), max(1, int(round(rate * len(profits))))) - 1
        ax.plot([rate * 100], [profits[index]], "o", color="#b91c1c")
        ax.annotate(
            f"{rate:.0%}: {profits[index]:,.0f}",
            xy=(rate * 100, profits[index]), xytext=(12, -18),
            textcoords="offset points", fontsize=9,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
                  "edgecolor": "none", "alpha": 0.85},
        )
    best_index = int(np.argmax(profits))
    ax.axvline(rates[best_index] * 100, color="#111827", ls=":", lw=1.2)
    ax.set(
        xlabel="Share of customers contacted (%)", ylabel="Net profit",
        title="Net profit against campaign size",
    )
    ax.legend(loc="lower left")
    return _save(fig, path)


def plot_model_comparison(comparison, path: Path, *, metric: str) -> Path:
    _apply_style()
    column = f"{metric}_mean"
    table = comparison.sort_values(column)
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(table) + 1.5))
    ax.barh(table["model"], table[column], xerr=table[f"{metric}_std"],
            color="#2563eb", alpha=0.85, capsize=3)
    ax.set(xlabel=metric.upper().replace("_", "-"), title=f"Cross-validated {metric.upper().replace('_', '-')}")
    return _save(fig, path)


def _encoded_view(pipeline, X) -> tuple[np.ndarray, np.ndarray]:
    """Apply the fitted preprocessing step and return matrix + column names.

    Permutation importance must run on the *encoded* columns, otherwise the
    importances belong to the raw columns and the names do not line up.
    """
    from src.features import transform_matrix

    return transform_matrix(pipeline, X)


def permutation_importance_table(
    pipeline, X, y, *, n_repeats: int = 5, seed: int = 42
) -> list[dict]:
    """Per-encoded-feature importance, sorted. Used by the plot and the app."""
    matrix, names = _encoded_view(pipeline, X)
    model = pipeline.named_steps["model"]
    result = permutation_importance(
        model, matrix, y, n_repeats=n_repeats, random_state=seed,
        scoring="average_precision", n_jobs=-1,
    )
    rows = [
        {"feature": str(name), "importance": float(mean), "std": float(std)}
        for name, mean, std in zip(names, result.importances_mean, result.importances_std)
    ]
    return sorted(rows, key=lambda row: row["importance"], reverse=True)


def plot_permutation_importance(pipeline, X, y, path: Path, *, top_n: int = 12,
                                seed: int = 42) -> Path:
    """Global feature importance on the encoded feature space."""
    _apply_style()
    rows = [row for row in permutation_importance_table(pipeline, X, y, seed=seed)
            if row["importance"] > 0][:top_n]
    if not rows:
        rows = permutation_importance_table(pipeline, X, y, seed=seed)[:top_n]

    labels = [row["feature"] for row in rows][::-1]
    means = [row["importance"] for row in rows][::-1]
    errors = [row["std"] for row in rows][::-1]

    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rows) + 1.6))
    ax.barh(labels, means, xerr=errors, color="#0f766e", capsize=2)
    ax.set(xlabel="Drop in PR-AUC when shuffled", title="What drives the prediction")
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def save_json(payload: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    return path
