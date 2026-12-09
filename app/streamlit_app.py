"""Streamlit demo: score one customer or a whole CSV with the saved model.

Run from the project root::

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import METRICS_PATH, RAW_FEATURES  # noqa: E402
from src.predict import ChurnPredictor  # noqa: E402

st.set_page_config(page_title="Customer churn prediction", page_icon="📉", layout="wide")

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 268.5,
}


@st.cache_resource(show_spinner="Loading model...")
def get_predictor() -> ChurnPredictor | None:
    try:
        return ChurnPredictor.load()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_metadata() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def risk_colour(band: str) -> str:
    return {"High": "#dc2626", "Medium": "#d97706", "Low": "#16a34a"}.get(band, "#374151")


def percent(value: float) -> str:
    return f"{value:.1%}"


def mean_std(frame: pd.DataFrame, metric: str) -> list[str]:
    """Format ``mean +/- std`` so the spread is visible next to every model."""
    means = frame[f"{metric}_mean"]
    stds = frame[f"{metric}_std"]
    return [f"{mean:.3f} ± {std:.3f}" for mean, std in zip(means, stds)]


predictor = get_predictor()
metadata = get_metadata()

st.title("📉 Customer churn prediction")
st.caption(
    "Predicts the probability that a subscription customer cancels, and turns that "
    "probability into a retention decision."
)

if predictor is None:
    st.error(
        "No trained model found. Run `python -m src.train` in the project root, "
        "then reload this page."
    )
    st.stop()

threshold = predictor.threshold
medium_cutoff, high_cutoff = predictor.band_cutoffs

st.sidebar.header("Model")
st.sidebar.write(f"**Algorithm:** {predictor.model_name}")
st.sidebar.write(f"**Calibration:** {predictor.calibration_method}")
st.sidebar.write(f"**Decision threshold:** {threshold:.2f}")
st.sidebar.write(
    f"**Risk bands:** High ≥ {high_cutoff:.2f}, Medium ≥ {medium_cutoff:.2f}"
)
if metadata.get("metrics", {}).get("test"):
    test = metadata["metrics"]["test"]
    st.sidebar.metric("Test PR-AUC", f"{test['pr_auc']:.3f}")
    st.sidebar.metric("Test ROC-AUC", f"{test['roc_auc']:.3f}")
    st.sidebar.metric("Test Brier score", f"{test['brier_score']:.3f}")
    st.sidebar.caption(
        f"Threshold chosen on calibrated out-of-fold data to maximise net profit "
        f"({metadata['business']['test_net_profit']:,.0f} on the test set)."
    )

single_tab, batch_tab, card_tab = st.tabs(["Single customer", "Batch scoring", "Model card"])

# --------------------------------------------------------------------------- #
# Single customer
# --------------------------------------------------------------------------- #
with single_tab:
    with st.form("customer_form"):
        left, middle, right = st.columns(3)

        with left:
            st.subheader("Profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"], index=1)
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 0, 72, 3)

        with middle:
            st.subheader("Services")
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=1)
            options = ["No", "Yes"] if internet != "No" else ["No internet service"]
            security = st.selectbox("Online security", options)
            support = st.selectbox("Tech support", options)
            streaming = st.selectbox("Streaming TV", options)

        with right:
            st.subheader("Billing")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check",
                 "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            monthly = st.number_input("Monthly charges", 10.0, 200.0, 89.5, step=0.5)
            total = st.number_input("Total charges", 0.0, 20000.0, 268.5, step=0.5)

        submitted = st.form_submit_button("Score customer", type="primary")

    if submitted:
        customer = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": "No" if internet != "No" else "No internet service",
            "DeviceProtection": "No" if internet != "No" else "No internet service",
            "TechSupport": support,
            "StreamingTV": streaming,
            "StreamingMovies": streaming,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }
        result = predictor.predict_one(customer)

        first, second, third = st.columns(3)
        first.metric("Churn probability", f"{result['churn_probability']:.1%}")
        second.metric("Risk band", result["risk_band"])
        third.metric("Decision", result["churn_prediction"])
        st.progress(min(1.0, result["churn_probability"]))
        st.markdown(
            f"<div style='padding:12px 16px;border-left:6px solid {risk_colour(result['risk_band'])};"
            f"background:#f8fafc;border-radius:6px'>{result['recommended_action']}</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"The probability is calibrated, so a score of 0.30 means about 30 in 100 such "
            f"customers churn. Bands come from the customer population: High is the top 10% "
            f"(score ≥ {high_cutoff:.2f}), Medium the next 20% (score ≥ {medium_cutoff:.2f}). "
            f"The model asks for a retention offer when the score is at least {threshold:.2f}, "
            "the threshold that maximises campaign profit on out-of-fold data."
        )

        # ---- SHAP: why this customer -------------------------------------- #
        if predictor.can_explain:
            st.markdown("**Top 5 factors for this customer**")
            explanation = predictor.explain_one(customer)
            factor_frame = pd.DataFrame(explanation["factors"])

            st.bar_chart(
                factor_frame.set_index("factor")["effect"],
                horizontal=True,
                color="#6366f1",
            )
            shown = factor_frame[["factor", "direction", "effect"]].rename(
                columns={
                    "factor": "Factor",
                    "direction": "Effect on risk",
                    "effect": "Log-odds change",
                }
            )
            shown["Log-odds change"] = shown["Log-odds change"].round(2)
            st.dataframe(shown, width="stretch", hide_index=True)
            st.caption(
                "Positive bars push the customer towards churn, negative bars away from it. "
                "These values come from SHAP on the underlying linear model, in log-odds. "
                "Calibration is monotone, so the direction is the same for the final probability."
            )
        else:
            st.info("This model has no SHAP explainer. Retrain with `python -m src.train`.")

# --------------------------------------------------------------------------- #
# Batch scoring
# --------------------------------------------------------------------------- #
with batch_tab:
    st.write(
        "Upload a CSV with the raw customer columns to score many customers at once. "
        "The output adds the churn probability, the risk band and a recommended action."
    )
    template = pd.DataFrame([SAMPLE_CUSTOMER])[RAW_FEATURES]
    st.download_button(
        "Download CSV template",
        template.to_csv(index=False).encode("utf-8"),
        file_name="churn_input_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Customer CSV", type=["csv"])
    if uploaded is not None:
        try:
            customers = pd.read_csv(uploaded)
            scored = predictor.predict_frame(customers)
        except (ValueError, pd.errors.ParserError) as error:
            st.error(f"Could not score this file: {error}")
        else:
            high_risk = int((scored["risk_band"] == "High").sum())
            average = float(scored["churn_probability"].mean())

            a, b, c = st.columns(3)
            a.metric("Customers scored", f"{len(scored):,}")
            b.metric("Flagged high risk", f"{high_risk:,}")
            c.metric("Average churn probability", f"{average:.1%}")

            st.dataframe(scored, width="stretch", height=320)
            st.bar_chart(scored["risk_band"].value_counts().reindex(["Low", "Medium", "High"]))
            st.download_button(
                "Download scored CSV",
                scored.to_csv(index=False).encode("utf-8"),
                file_name="churn_scores.csv",
                mime="text/csv",
            )

# --------------------------------------------------------------------------- #
# Model card
# --------------------------------------------------------------------------- #
with card_tab:
    if not metadata:
        st.info("Train the model to populate this tab: `python -m src.train`")
    else:
        dataset = metadata["dataset"]
        test = metadata["metrics"]["test"]
        business = metadata["business"]
        figures = metadata.get("figures", {})

        st.subheader("Data")
        source_name = Path(str(dataset.get("source", ""))).name or "unknown file"
        st.write(
            f"{dataset['rows']:,} customers from `{source_name}`, churn rate "
            f"{dataset['churn_rate']:.1%}. "
            f"Train {dataset['train_rows']:,} / test {dataset['test_rows']:,} "
            f"({int(metadata['test_size'] * 100)}% hold-out, stratified)."
        )
        if source_name == "customers.csv":
            st.warning(
                "This model was trained on the simulated fallback dataset. Put "
                "`WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/raw/` and retrain for "
                "the real numbers."
            )

        st.subheader("Hold-out performance")
        metrics_table = pd.DataFrame(
            {
                "Metric": ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1",
                           "Specificity", "Brier score"],
                "Value": [test["pr_auc"], test["roc_auc"], test["precision"],
                          test["recall"], test["f1"], test["specificity"],
                          test["brier_score"]],
            }
        )
        metrics_table["Value"] = metrics_table["Value"].round(3)
        st.dataframe(metrics_table, width="stretch", hide_index=True)
        st.caption(
            f"Computed at threshold {threshold:.2f}. PR-AUC is the main metric because "
            f"only {test['base_rate']:.0%} of customers churn."
        )

        # ---- calibration -------------------------------------------------- #
        calibration = metadata.get("calibration", {})
        report = calibration.get("test") or {}
        st.subheader("Probability calibration")
        if report:
            c1, c2, c3 = st.columns(3)
            c1.metric("Brier score", f"{report['brier_score']:.3f}")
            c2.metric("Naive baseline", f"{report['brier_naive']:.3f}", help="Always predicts the base rate.")
            c3.metric("Brier skill score", f"{report['brier_skill_score']:.3f}")
            st.write(
                f"The model is calibrated with **{calibration.get('method', 'none')}**, chosen "
                "because it had the lowest out-of-fold Brier score. The naive baseline predicts "
                f"the base rate ({report['base_rate']:.1%}) for every customer. The mean predicted "
                f"probability is {report['mean_predicted_probability']:.1%}, so the scores are on "
                "the same scale as the real churn rate."
            )
            trials = pd.DataFrame(calibration.get("trials", []))
            if not trials.empty:
                trials = trials.rename(
                    columns={
                        "method": "Method",
                        "brier_score": "Brier (OOF)",
                        "pr_auc": "PR-AUC (OOF)",
                        "roc_auc": "ROC-AUC (OOF)",
                        "mean_probability": "Mean probability",
                    }
                ).round(4)
                st.dataframe(trials, width="stretch", hide_index=True)
            path = Path(figures.get("calibration", ""))
            if path.exists():
                st.image(str(path), width="stretch")
        else:
            st.info("Retrain the model to record calibration numbers.")

        # ---- risk bands --------------------------------------------------- #
        bands = metadata.get("risk_bands", {})
        band_rows = bands.get("test", [])
        st.subheader("Risk bands")
        if band_rows:
            st.write(bands.get("definition", ""))
            band_table = pd.DataFrame(band_rows)[
                ["band", "customers", "share", "churn_rate", "mean_probability"]
            ].rename(
                columns={
                    "band": "Band",
                    "customers": "Customers",
                    "share": "Share of base",
                    "churn_rate": "Actual churn rate",
                    "mean_probability": "Mean predicted",
                }
            )
            band_table["Share of base"] = band_table["Share of base"].map(percent)
            band_table["Actual churn rate"] = band_table["Actual churn rate"].map(percent)
            band_table["Mean predicted"] = band_table["Mean predicted"].map(percent)
            st.dataframe(band_table, width="stretch", hide_index=True)
            st.caption(
                "Bands are quantiles of the calibrated probability, not fixed cut-offs, so "
                "the High band holds about 10% of customers whatever the churn rate is. "
                "The churn rate column shows how many of them really left."
            )
        else:
            st.info("Retrain the model to record the band table.")

        # ---- business view ------------------------------------------------ #
        st.subheader("Business view")
        st.write(
            f"Contacting {business['customers_contacted']:,} customers at "
            f"{business['offer_cost']:.0f} per offer returns "
            f"{business['test_net_profit']:,.0f} net profit, against 0 for no campaign. "
            f"Assumptions: {business['retention_success_rate']:.0%} of contacted churners stay, "
            f"{business['remaining_months']:.0f} months of revenue saved, "
            f"average monthly revenue {business['monthly_revenue_assumption']:.2f}."
        )

        budget_rows = metadata.get("budget", {}).get("at_contact_rates", [])
        st.markdown("**Net profit against campaign size (budget view)**")
        if budget_rows:
            budget_table = pd.DataFrame(budget_rows)[
                ["contact_rate", "contacted", "churners_caught", "precision", "net_profit"]
            ].rename(
                columns={
                    "contact_rate": "Budget (top % contacted)",
                    "contacted": "Customers contacted",
                    "churners_caught": "Churners caught",
                    "precision": "Precision",
                    "net_profit": "Net profit",
                }
            )
            budget_table["Budget (top % contacted)"] = (
                budget_table["Budget (top % contacted)"].map(percent)
            )
            budget_table["Precision"] = budget_table["Precision"].map(percent)
            budget_table["Net profit"] = budget_table["Net profit"].round(0)
            st.dataframe(budget_table, width="stretch", hide_index=True)
        path = Path(figures.get("budget", ""))
        if path.exists():
            st.image(str(path), width="stretch")

        # ---- sensitivity -------------------------------------------------- #
        sensitivity = metadata.get("sensitivity", [])
        st.subheader("Sensitivity to the cost assumptions")
        if sensitivity:
            st.write(
                "Offer cost, saved revenue and the retention rate each move by ±50%. The "
                "threshold is picked again on out-of-fold data for every case, then profit is "
                "measured on the hold-out set."
            )
            sensitivity_table = pd.DataFrame(sensitivity)[
                ["offer_cost", "remaining_months", "retention_rate", "threshold", "contacted", "net_profit"]
            ].rename(
                columns={
                    "offer_cost": "Offer cost",
                    "remaining_months": "Months saved",
                    "retention_rate": "Retention rate",
                    "threshold": "Threshold",
                    "contacted": "Contacted",
                    "net_profit": "Net profit",
                }
            )
            sensitivity_table["Net profit"] = sensitivity_table["Net profit"].round(0)
            sensitivity_table["Threshold"] = sensitivity_table["Threshold"].round(2)
            sensitivity_table["Retention rate"] = sensitivity_table["Retention rate"].map(percent)
            st.dataframe(sensitivity_table, width="stretch", hide_index=True)
            st.caption(
                "Offer cost, saved revenue and the retention rate each move by ±50%. "
                "A cheaper offer or a higher retention rate lowers the threshold and widens "
                "the campaign; a smaller saved revenue does the reverse."
            )
        else:
            st.info("Retrain the model to record the sensitivity table.")

        # ---- segments ----------------------------------------------------- #
        segments = metadata.get("segments", [])
        st.subheader("Segments: where the churn is")
        if segments:
            segment_table = pd.DataFrame(segments)[
                ["contract", "tenure_group", "customers", "share",
                 "churn_rate", "mean_probability", "recommended_action"]
            ].rename(
                columns={
                    "contract": "Contract",
                    "tenure_group": "Tenure group",
                    "customers": "Customers",
                    "share": "Share",
                    "churn_rate": "Churn rate",
                    "mean_probability": "Mean predicted",
                    "recommended_action": "Recommended action",
                }
            )
            segment_table["Share"] = segment_table["Share"].map(percent)
            segment_table["Churn rate"] = segment_table["Churn rate"].map(percent)
            segment_table["Mean predicted"] = segment_table["Mean predicted"].map(percent)
            st.dataframe(segment_table, width="stretch", hide_index=True)
            st.caption("Churn rate is measured on all customers; the mean predicted column comes from the model.")
        else:
            st.info("Retrain the model to record the segment table.")

        st.subheader("Cross-validated comparison")
        comparison = pd.DataFrame(metadata["comparison"])
        display_columns = [c for c in comparison.columns
                           if c in {"model", "pr_auc_mean", "pr_auc_std", "roc_auc_mean",
                                    "f1_mean", "accuracy_mean", "fit_seconds"}]
        comparison_table = comparison[display_columns].copy()
        comparison_table.insert(1, "PR-AUC (mean ± std)", mean_std(comparison, "pr_auc"))
        numeric_columns = [column for column in display_columns if column != "model"]
        comparison_table[numeric_columns] = comparison_table[numeric_columns].round(4)
        st.dataframe(comparison_table, width="stretch", hide_index=True)
        selection = metadata.get("model_selection", {})
        if selection:
            st.caption(
                f"{selection.get('rule', '')} "
                f"(gap {abs(selection.get('pr_auc_gap', 0)):.4f} "
                f"vs one std {selection.get('one_std', 0):.4f})."
            )

        for key, title in (("roc_pr", "ROC and precision-recall"),
                           ("confusion", "Confusion matrix"),
                           ("threshold", "Profit by threshold"),
                           ("importance", "Permutation importance")):
            path = Path(figures.get(key, ""))
            if path.exists():
                st.subheader(title)
                st.image(str(path), width="stretch")

        # ---- SHAP --------------------------------------------------------- #
        explanation = metadata.get("explanation", {})
        if explanation:
            st.subheader("SHAP explanations")
            if explanation.get("method"):
                st.write(explanation["method"])
            if explanation.get("note"):
                st.caption(explanation["note"])
            shap_rows = explanation.get("global", [])
            if shap_rows:
                shap_table = pd.DataFrame(shap_rows)[["label", "mean_abs_shap"]].rename(
                    columns={"label": "Feature", "mean_abs_shap": "Mean |SHAP|"}
                )
                shap_table["Mean |SHAP|"] = shap_table["Mean |SHAP|"].round(3)
                st.dataframe(shap_table, width="stretch", hide_index=True)
            path = Path(explanation.get("figure", ""))
            if path.exists():
                st.image(str(path), width="stretch")

        st.subheader("Limitations")
        st.markdown(
            "- The Kaggle file is not in the repository; without it the metrics come from a "
            "simulated dataset.\n"
            "- The profit numbers depend on the stated business assumptions.\n"
            "- Permutation importance is global; it does not explain a single customer.\n"
            "- Risk bands are quantiles of the scored population, so a very different customer "
            "mix shifts them.\n"
            "- The model is a point-in-time snapshot. Retrain when behaviour drifts."
        )
