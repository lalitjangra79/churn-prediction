"""Train, compare, select and persist the churn model.

Run with::

    python -m src.train

Steps
-----
1. load and clean the dataset (simulated on first run);
2. stratified train/test split;
3. cross-validate five candidate models inside the full pipeline;
4. pick the best model on mean cross-validated PR-AUC;
5. calibrate its probabilities (sigmoid or isotonic, whichever has the lower
   out-of-fold Brier score);
6. choose the decision threshold on out-of-fold *calibrated* probabilities,
   using business profit instead of the default 0.5;
7. set the risk-band cut-offs as quantiles of those probabilities;
8. refit on the whole training set and report on the untouched test set:
   metrics, calibration, bands, budget view, sensitivity and segments;
9. save the artifact, metrics, comparison table and figures.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict

from src import evaluate
from src.config import (
    BUSINESS,
    COMPARISON_PATH,
    CV_SPLITS,
    DATA_PATH,
    FIGURE_DIR,
    METRICS_PATH,
    MODEL_PATH,
    POSITIVE_LABEL,
    PRIMARY_METRIC,
    RANDOM_STATE,
    RISK_BAND_QUANTILES,
    SEGMENTS_PATH,
    SENSITIVITY_PATH,
    SHAP_SAMPLE_SIZE,
    SHAP_TOP_FEATURES,
    TARGET,
    TEST_SIZE,
    ensure_directories,
)
from src.data import load_dataframe, resolve_data_path, train_test_frames
from src.explain import ChurnExplainer, plot_shap_summary
from src.features import (
    base_estimator,
    build_calibrated_pipeline,
    build_model_pipeline,
    transform_matrix,
)

#: Calibration methods tried, in order. Sigmoid is simpler; isotonic is more
#: flexible. The out-of-fold Brier score decides which one is used.
CALIBRATION_METHODS = ("sigmoid", "isotonic")

#: Simplicity order, lowest first. Used to break a statistical tie: when two
#: models are within one standard deviation, the earlier one is preferred.
MODEL_COMPLEXITY = {
    "LogisticRegression": 0,
    "GradientBoosting": 1,
    "HistGradientBoosting": 2,
    "RandomForest": 3,
    "DummyBaseline": 9,
}

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "accuracy": "accuracy",
}


def candidate_models(seed: int = RANDOM_STATE) -> dict[str, tuple[object, bool]]:
    """Name -> (estimator, scale_numeric).

    Linear models need scaled inputs; tree ensembles do not. ``class_weight``
    handles the class imbalance without resampling, which keeps the
    probability estimates usable for the profit calculation.
    """
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                               random_state=seed),
            True,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
            ),
            False,
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(
                n_estimators=250, learning_rate=0.05, max_depth=3,
                subsample=0.9, random_state=seed,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=300, max_leaf_nodes=31,
                l2_regularization=1.0, class_weight="balanced", random_state=seed,
            ),
            False,
        ),
        "DummyBaseline": (DummyClassifier(strategy="prior", random_state=seed), False),
    }


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_splits: int,
    seed: int,
    models: dict | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Cross-validate every candidate and return one row per model."""
    models = models or candidate_models(seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []

    for name, (estimator, scale_numeric) in models.items():
        started = time.perf_counter()
        pipeline = build_model_pipeline(estimator, scale_numeric=scale_numeric)
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1,
            error_score="raise",
        )
        row = {"model": name, "fit_seconds": round(time.perf_counter() - started, 2)}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        rows.append(row)
        if verbose:
            print(
                f"  [cv] {name:<22} pr_auc={row['pr_auc_mean']:.4f}"
                f" (+/-{row['pr_auc_std']:.4f})  roc_auc={row['roc_auc_mean']:.4f}"
                f"  f1={row['f1_mean']:.4f}  {row['fit_seconds']:.1f}s"
            )

    return pd.DataFrame(rows).sort_values(f"{PRIMARY_METRIC}_mean", ascending=False).reset_index(drop=True)


def choose_model(comparison: pd.DataFrame) -> tuple[str, dict]:
    """Pick the model, and prefer the simpler one when the top two are tied.

    ``comparison`` is the cross-validation table, sorted by mean PR-AUC. A gap
    smaller than one standard deviation is noise, not a win, so every model
    inside that window is a candidate and the simplest of them is used.
    """
    usable = comparison[comparison["model"] != "DummyBaseline"]
    top_row = usable.iloc[0]
    close = usable[
        usable["pr_auc_mean"] >= top_row["pr_auc_mean"] - top_row["pr_auc_std"]
    ]
    chosen_row = min(close.itertuples(), key=lambda row: MODEL_COMPLEXITY.get(row.model, 9))
    other = usable[usable["model"] != chosen_row.model]
    runner_up = other.iloc[0] if len(other) else top_row
    gap = float(chosen_row.pr_auc_mean) - float(runner_up["pr_auc_mean"])
    one_std = float(max(float(chosen_row.pr_auc_std), float(runner_up["pr_auc_std"])))

    return str(chosen_row.model), {
        "chosen": str(chosen_row.model),
        "chosen_pr_auc": float(chosen_row.pr_auc_mean),
        "top_by_pr_auc": str(top_row["model"]),
        "runner_up": str(runner_up["model"]),
        "pr_auc_gap": gap,
        "one_std": one_std,
        "within_one_std": bool(abs(gap) <= one_std),
        "rule": (
            "When the top two models are within one standard deviation of "
            "cross-validated PR-AUC, the difference is not meaningful and the "
            "simpler, explainable model is used."
        ),
    }


def select_calibration(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    estimator,
    scale_numeric: bool,
    n_splits: int,
    seed: int,
    verbose: bool = True,
) -> tuple[dict, list[dict]]:
    """Try each calibration method and keep the one with the lowest OOF Brier.

    Returns ``(best, trials)``. ``best`` also carries the out-of-fold
    probabilities, which are the honest input for the threshold and the bands.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    trials = []
    for method in CALIBRATION_METHODS:
        pipeline = build_calibrated_pipeline(
            estimator, scale_numeric=scale_numeric, method=method, cv=n_splits
        )
        probability = cross_val_predict(
            pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        row = {
            "method": method,
            "brier_score": float(brier_score_loss(y_train, probability)),
            "pr_auc": float(average_precision_score(y_train, probability)),
            "roc_auc": float(roc_auc_score(y_train, probability)),
            "mean_probability": float(np.mean(probability)),
        }
        trials.append({**row, "probability": probability})
        if verbose:
            print(
                f"  [calibration] {method:<9} brier={row['brier_score']:.4f}"
                f"  pr_auc={row['pr_auc']:.4f}  mean_p={row['mean_probability']:.3f}"
                f"  (churn rate {float(np.mean(y_train)):.3f})"
            )

    best = min(trials, key=lambda trial: trial["brier_score"])
    summary = [{key: value for key, value in trial.items() if key != "probability"}
               for trial in trials]
    if verbose:
        print(f"  [calibration] selected {best['method']} (lowest out-of-fold Brier)")
    return best, summary


def train(
    *,
    data_path: str | None = None,
    n_splits: int = CV_SPLITS,
    seed: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    verbose: bool = True,
) -> dict:
    """Run the full training job and return the saved metadata."""
    ensure_directories()
    started = time.perf_counter()

    source_path = resolve_data_path(data_path) or str(DATA_PATH)
    df = load_dataframe(data_path)
    y_all = (df[TARGET] == POSITIVE_LABEL).astype(int)
    if verbose:
        print(f"[data] rows={len(df):,}  churn_rate={y_all.mean():.3f}  source={source_path}")

    X_train, X_test, y_train, y_test = train_test_frames(
        df, test_size=test_size, seed=seed
    )
    # The id is not a feature and must not leak into the model.
    X_train = X_train.drop(columns=["customerID"], errors="ignore")
    X_test = X_test.drop(columns=["customerID"], errors="ignore")

    if verbose:
        print(f"[split] train={len(X_train):,}  test={len(X_test):,}")

    if verbose:
        print("[cv] cross-validating candidates (this takes a minute)")
    comparison = cross_validate_models(
        X_train, y_train, n_splits=n_splits, seed=seed, verbose=verbose
    )
    comparison.to_csv(COMPARISON_PATH, index=False)

    best_name, selection = choose_model(comparison)
    if verbose:
        print(
            f"[select] {best_name} (pr_auc {selection['chosen_pr_auc']:.4f}); "
            f"gap to {selection['runner_up']} is {abs(selection['pr_auc_gap']):.4f} "
            f"against one std of {selection['one_std']:.4f}"
            + (" -> not meaningful, simplest model kept" if selection["within_one_std"] else "")
        )
    estimator, scale_numeric = candidate_models(seed)[best_name]

    if verbose:
        print("[calibration] sigmoid vs isotonic, nested cross-validation")
    calibration, calibration_trials = select_calibration(
        X_train, y_train, estimator=estimator, scale_numeric=scale_numeric,
        n_splits=n_splits, seed=seed, verbose=verbose,
    )
    calibration_method = str(calibration["method"])
    oof_probability = calibration["probability"]

    # Threshold and risk bands both come from the calibrated out-of-fold scores.
    monthly_revenue = float(pd.to_numeric(X_train["MonthlyCharges"]).mean())
    threshold, oof_profit = evaluate.best_threshold_by_profit(
        y_train, oof_probability, monthly_revenue=monthly_revenue
    )
    cutoffs = evaluate.band_cutoffs(oof_probability)
    if verbose:
        print(
            f"[threshold] selected {threshold:.2f} on calibrated out-of-fold data "
            f"(net profit {oof_profit:,.0f})"
        )
        print(
            f"[bands] high >= {cutoffs[1]:.2f} (top 10%), "
            f"medium >= {cutoffs[0]:.2f} (next 20%)"
        )

    pipeline = build_calibrated_pipeline(
        estimator, scale_numeric=scale_numeric, method=calibration_method, cv=n_splits
    )
    pipeline.fit(X_train, y_train)
    test_probability = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate.classification_metrics(
        y_test, test_probability, threshold=threshold, monthly_revenue=monthly_revenue
    )
    oof_metrics = evaluate.classification_metrics(y_train, oof_probability, threshold=threshold)

    calibration_test = evaluate.calibration_report(y_test, test_probability)
    calibration_oof = evaluate.calibration_report(y_train, oof_probability)
    band_rows = evaluate.risk_band_table(y_test, test_probability, cutoffs)
    budget_rows = evaluate.profit_at_contact_rates(
        y_test, test_probability, monthly_revenue=monthly_revenue
    )
    sensitivity_rows = evaluate.sensitivity_table(
        y_train, oof_probability, y_test, test_probability, monthly_revenue=monthly_revenue
    )
    segment_rows = evaluate.segment_table(
        df, y_all, pipeline.predict_proba(df)[:, 1]
    )

    # ---- SHAP on the base estimator ------------------------------------- #
    # The calibrated wrapper cannot be explained, and its monotone link leaves
    # the sign of the log-odds contributions unchanged. So a second, plain
    # estimator of the same type is fitted on the encoded training matrix.
    encoded_train, feature_names = transform_matrix(pipeline, X_train)
    encoded_test, _ = transform_matrix(pipeline, X_test)
    base_model = clone(base_estimator(pipeline)).fit(encoded_train, y_train)
    rng = np.random.default_rng(seed)
    background_rows = rng.choice(
        len(encoded_train), size=min(200, len(encoded_train)), replace=False
    )
    explainer = ChurnExplainer(base_model, encoded_train[background_rows], feature_names)
    shap_rows_index = rng.choice(
        len(encoded_test), size=min(SHAP_SAMPLE_SIZE, len(encoded_test)), replace=False
    )
    shap_values = explainer.explain(encoded_test[shap_rows_index])
    shap_table = explainer.global_importance(shap_values, top_n=SHAP_TOP_FEATURES)
    shap_figure = plot_shap_summary(
        shap_table, FIGURE_DIR / "shap_summary.png",
        title="What drives the churn score (SHAP)",
    )
    if verbose:
        print(
            f"[shap] {len(shap_rows_index)} hold-out rows, base model "
            f"{type(base_model).__name__}, top feature "
            f"{shap_table[0]['label']} ({shap_table[0]['mean_abs_shap']:.3f})"
        )

    # Baseline: never contact anyone.
    baseline_profit = 0.0
    test_profit = test_metrics["profit_net_profit"]

    figures = {
        "roc_pr": evaluate.plot_roc_and_pr(y_test, test_probability, FIGURE_DIR / "roc_pr_curve.png"),
        "confusion": evaluate.plot_confusion(
            y_test, (test_probability >= threshold).astype(int), FIGURE_DIR / "confusion_matrix.png"
        ),
        "threshold": evaluate.plot_threshold_profit(
            y_test, test_probability, FIGURE_DIR / "threshold_profit.png",
            monthly_revenue=monthly_revenue, chosen_threshold=threshold,
        ),
        "comparison": evaluate.plot_model_comparison(
            comparison, FIGURE_DIR / "model_comparison.png", metric=PRIMARY_METRIC
        ),
        "importance": evaluate.plot_permutation_importance(
            pipeline, X_test, y_test, FIGURE_DIR / "permutation_importance.png", seed=seed
        ),
        "calibration": evaluate.plot_calibration(
            y_test, test_probability, FIGURE_DIR / "calibration_curve.png"
        ),
        "budget": evaluate.plot_profit_vs_budget(
            y_test, test_probability, FIGURE_DIR / "profit_vs_budget.png",
            monthly_revenue=monthly_revenue,
        ),
        "shap": shap_figure,
    }
    importance = evaluate.permutation_importance_table(pipeline, X_test, y_test, seed=seed)[:15]

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": best_name,
        "threshold": threshold,
        "cv_folds": n_splits,
        "random_state": seed,
        "test_size": test_size,
        "dataset": {
            "rows": int(len(df)),
            "churn_rate": float(y_all.mean()),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "source": source_path,
        },
        "metrics": {
            "primary_metric": PRIMARY_METRIC,
            "test": test_metrics,
            "out_of_fold": oof_metrics,
        },
        "business": {
            **BUSINESS.to_dict(),
            "monthly_revenue_assumption": monthly_revenue,
            "test_net_profit": test_profit,
            "baseline_net_profit": baseline_profit,
            "profit_per_contact": test_metrics["profit_profit_per_contact"],
            "customers_contacted": test_metrics["profit_contacted"],
        },
        "model_selection": selection,
        "explanation": {
            "method": (
                f"SHAP {type(explainer.explainer).__name__} on a plain "
                f"{type(base_model).__name__} fitted on the encoded training matrix"
            ),
            "base_model": type(base_model).__name__,
            "rows": int(len(shap_rows_index)),
            "note": (
                "SHAP explains the base model's log-odds. Calibration is a "
                "monotone link from log-odds to probability, so the sign and "
                "the order of the factors still hold for the final probability."
            ),
            "global": shap_table,
            "figure": str(shap_figure),
        },
        "calibration": {
            "method": calibration_method,
            "inner_folds": n_splits,
            "test": calibration_test,
            "out_of_fold": calibration_oof,
            "trials": calibration_trials,
        },
        "risk_bands": {
            "definition": (
                "Quantiles of the calibrated probability: High = top 10%, "
                "Medium = next 20%, Low = the rest."
            ),
            "quantiles": dict(RISK_BAND_QUANTILES),
            "cutoffs": [cutoffs[0], cutoffs[1]],
            "test": band_rows,
        },
        "budget": {
            "at_contact_rates": budget_rows,
            "curve_figure": "reports/figures/profit_vs_budget.png",
        },
        "sensitivity": sensitivity_rows,
        "segments": segment_rows,
        "comparison": comparison.to_dict(orient="records"),
        "top_features": importance,
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "numpy": np.__version__,
        },
        "figures": {name: str(path) for name, path in figures.items()},
    }

    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": threshold,
            "band_cutoffs": cutoffs,
            "explainer": explainer,
            "metadata": metadata,
        },
        MODEL_PATH,
    )
    evaluate.save_json(metadata, METRICS_PATH)
    pd.DataFrame(sensitivity_rows).to_csv(SENSITIVITY_PATH, index=False)
    pd.DataFrame(segment_rows).to_csv(SEGMENTS_PATH, index=False)

    elapsed = time.perf_counter() - started
    if verbose:
        print("\n[saved]")
        print(f"  model      -> {MODEL_PATH}")
        print(f"  metrics    -> {METRICS_PATH}")
        print(f"  comparison -> {COMPARISON_PATH}")
        print(f"  sensitivity-> {SENSITIVITY_PATH}")
        print(f"  segments   -> {SEGMENTS_PATH}")
        print(f"  figures    -> {FIGURE_DIR}")
        print(
            f"\n[test] pr_auc={test_metrics['pr_auc']:.4f}  roc_auc={test_metrics['roc_auc']:.4f}"
            f"  recall={test_metrics['recall']:.3f}  precision={test_metrics['precision']:.3f}"
        )
        print(
            f"[calibration] {calibration_method}: brier={calibration_test['brier_score']:.4f} "
            f"vs naive {calibration_test['brier_naive']:.4f} "
            f"(skill {calibration_test['brier_skill_score']:.3f}, "
            f"mean p {calibration_test['mean_predicted_probability']:.3f})"
        )
        for row in band_rows:
            print(
                f"[band] {row['band']:<6} {row['share']:>6.1%} of customers"
                f"  churn rate {row['churn_rate']:.1%}  (p >= {row['probability_from']:.2f})"
            )
        for row in budget_rows:
            print(
                f"[budget] top {row['contact_rate']:.0%} contacted: "
                f"{row['net_profit']:,.0f} profit, {row['churners_caught']} churners caught"
            )
        print(
            f"[business] contacted {test_metrics['profit_contacted']} customers, "
            f"net profit {test_profit:,.0f} (vs {baseline_profit:,.0f} for no campaign)"
        )
        print(f"[done] {elapsed:.1f}s")

    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the customer churn model.")
    parser.add_argument("--data", default=None, help="path to a churn CSV (optional)")
    parser.add_argument("--folds", type=int, default=CV_SPLITS, help="cross-validation folds")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="random state")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="test split share")
    parser.add_argument("--quiet", action="store_true", help="print less")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train(
        data_path=args.data,
        n_splits=args.folds,
        seed=args.seed,
        test_size=args.test_size,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
