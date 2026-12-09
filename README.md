# Customer Churn Prediction

**Problem statement.** A subscription business loses about 26.5% of its customers each
year. Contacting every customer with a retention offer is too expensive, and ignoring them
loses revenue. This project predicts which customers will churn and picks the probability
cut-off that maximises campaign profit, given an offer cost, a retention success rate and
the revenue a saved customer keeps.

Predict which subscription customers will cancel, and decide **who to contact** with a
retention offer so that the campaign makes money.

Most churn projects stop at "accuracy 80%". This one answers the question a business
actually asks: *at which probability should we spend 50 on a retention offer?*
The threshold is chosen from out-of-fold data by maximising net profit, not by using 0.5.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)
![Streamlit](https://img.shields.io/badge/streamlit-demo-ff4b4b)
![CI](https://github.com/lalitjangra79/churn-prediction/actions/workflows/ci.yml/badge.svg)

- **Live demo:** [https://churn-predictor-1905.streamlit.app](https://churn-predictor-1905.streamlit.app)
- **CI:** GitHub Actions runs the test suite and a training smoke test on every push
  (`.github/workflows/ci.yml`).

---

## Results

Hold-out set: 1,409 customers (20%), never seen during training or threshold selection.
Churn rate 26.5%. Metric that matters: **PR-AUC**, because the classes are imbalanced.

| Metric | Hold-out value |
|---|---|
| PR-AUC (average precision) | **0.655** (baseline 0.265) |
| ROC-AUC | **0.846** |
| Precision @ chosen threshold | 0.465 |
| Recall @ chosen threshold | 0.880 |
| F1 | 0.608 |
| Specificity | 0.634 |
| Brier score (calibration) | **0.136** (naive baseline 0.195) |

Model comparison, 5-fold stratified CV on the training set, selected on PR-AUC:

| Model | ROC-AUC | PR-AUC | F1 @ 0.5 | Fit time |
|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.847 ± 0.012 | **0.660 ± 0.017** | 0.630 | 3 s |
| Gradient Boosting | 0.846 ± 0.011 | 0.660 ± 0.020 | 0.575 | 4 s |
| Random Forest | 0.844 ± 0.009 | 0.654 ± 0.024 | 0.633 | 4 s |
| Histogram Gradient Boosting | 0.832 ± 0.006 | 0.634 ± 0.023 | 0.618 | 2 s |
| Dummy (predict the base rate) | 0.500 | 0.265 | 0.000 | <1 s |

Logistic Regression and Gradient Boosting are within one standard deviation of
PR-AUC (gap 0.0004 against 0.0200), so the difference is not meaningful and
the simpler, explainable model (Logistic Regression) is used.

**Business result.** At the profit-optimal threshold of **0.19**, the model flags 708 of
1,409 customers. With a 50 offer cost, 35% offer acceptance and 12 months of saved revenue,
that is **54,320 net profit** against 0 for "do not run a campaign" (76.72 per contact).
The confusion matrix is 329 churners caught, 45 missed, 379 offers wasted on customers
who would have stayed.

A cheap offer compared with a lost customer means recall matters more than precision here:
at this threshold 50.3% of all 7,043 customers are flagged, and those customers are still
scored at 19% risk or more, because the probabilities are calibrated. A more expensive offer
raises the threshold and shrinks the contact list — the three numbers in `src/config.py`
drive it.

The profit-optimal threshold (0.19) contacts about 49% of customers, more than the
High + Medium bands (about 31%), because the bands are population quantiles of the score
while the threshold is a money cut-off: a cheap offer makes it worth contacting anyone
whose expected saved revenue exceeds the offer cost, including many customers below the
Medium band.

### Probability calibration

`class_weight="balanced"` makes a model that ranks customers well but reports scores that are
too high: the raw model put the average customer at 41% churn against a real 26.5%. The final
model is wrapped in `CalibratedClassifierCV`, and both methods are scored by out-of-fold
Brier; the lower one is kept.

| Method | Brier (out-of-fold) | PR-AUC | Mean probability |
|---|---|---|---|
| **Sigmoid (selected)** | **0.1344** | 0.658 | 0.266 |
| Isotonic | 0.1347 | 0.658 | 0.266 |

On the hold-out set the calibrated model scores **Brier 0.136** against **0.195** for the naive
baseline that predicts the base rate for everybody: a **Brier skill score of 0.302**. The mean
predicted probability is 26.8% against a 26.5% churn rate, so a score of 0.5 really does mean
"about one in two".

![Calibration curve](reports/figures/calibration_curve.png)

The point is not only honesty. A calibrated probability can be multiplied by revenue, so the
profit curve and the risk bands below use the probability as a real expected churn rate.

### Risk bands

Fixed 0.3 / 0.6 cut-offs do not survive a change of model or data. The bands are quantiles of
the calibrated score instead, fitted on out-of-fold data and saved with the model:
**High = top 10% (score 0.66 and up), Medium = next 20% (0.39 and up), Low = the rest.**

| Band | Share of hold-out | Actual churn rate | Mean predicted |
|---|---|---|---|
| High | 10.5% | **73.6%** | 74.9% |
| Medium | 20.2% | **49.6%** | 51.3% |
| Low | 69.3% | **12.7%** | 12.4% |

The High band is small and mostly right: three of four customers in it really left. The old
threshold split put half the base in "High" at a 26.5% churn rate, which told a reviewer nothing.

### Budget: net profit against campaign size

| Budget (top share contacted) | Customers | Churners caught | Precision | Net profit |
|---|---|---|---|---|
| Top 10% | 141 | 106 | 75% | 21,857 |
| Top 20% | 282 | 188 | 67% | 37,169 |
| Top 30% | 423 | 247 | 58% | 46,208 |
| Profit-optimal (50.3%) | 708 | 329 | 46.5% | 54,320 |

Profit keeps rising up to about half the base because the offer (50) is cheap against the
revenue it protects. Precision falls from 75% to 47% over that range, which is the trade the
business is buying. `reports/figures/profit_vs_budget.png` shows the whole curve.

![Profit against campaign size](reports/figures/profit_vs_budget.png)

### Sensitivity to the cost assumptions

Offer cost, saved revenue and the retention success rate each move by ±50% (a 3 × 3 × 3 grid
of 27 cases). For every case the threshold is picked again on out-of-fold data, then profit is
measured on the hold-out set. The table below fixes retention at its base value of 35%.

| Offer cost | Months saved | Retention | Threshold | Contacted | Net profit |
|---|---|---|---|---|---|
| 25 | 6 | 35% | 0.19 | 708 | 27,160 |
| 25 | 12 | 35% | 0.07 | 965 | 75,413 |
| 25 | 18 | 35% | 0.07 | 965 | 125,181 |
| **50** | **6** | **35%** | **0.38** | **446** | **12,061** |
| **50** | **12** | **35%** | **0.19** | **708** | **54,320** |
| **50** | **18** | **35%** | **0.11** | **853** | **102,157** |
| 75 | 6 | 35% | 0.51 | 283 | 4,546 |
| 75 | 12 | 35% | 0.30 | 534 | 36,853 |
| 75 | 18 | 35% | 0.19 | 708 | 81,480 |

The middle row is the default. The corners matter: a 75 offer that saves only 6 months of
revenue earns 1,367, so the campaign nearly stops paying. The threshold moves from 0.07 to
0.63 across the grid, which is why it is learned and not hard-coded. The full grid is in
`reports/sensitivity.csv`.

### Segments: where the churn is

| Contract | Tenure group | Customers | Share | Churn rate | Recommended action |
|---|---|---|---|---|---|
| Month-to-month | New (0-6) | 1,413 | 20.1% | 55.2% | Offer a 12-month contract with a discount in the first weeks. |
| Month-to-month | Developing (7-24) | 1,318 | 18.7% | 39.6% | Call first: bundle tech support with a small discount. |
| Month-to-month | Loyal (25+) | 1,144 | 16.2% | 30.9% | Price check only: they stay, so a big offer wastes money. |
| One year | New (0-6) | 39 | 0.6% | 10.3% | Send a welcome add-on offer, no discount needed. |
| One year | Developing (7-24) | 282 | 4.0% | 8.9% | Upsell an add-on and confirm the renewal date. |
| One year | Loyal (25+) | 1,152 | 16.4% | 11.9% | Keep on standard service; review at renewal. |
| Two year | New (0-6) | 29 | 0.4% | 0.0% | No campaign: the contract already protects revenue. |
| Two year | Developing (7-24) | 129 | 1.8% | 0.0% | No campaign: monitor service quality only. |
| Two year | Loyal (25+) | 1,537 | 21.8% | 3.1% | No campaign: use them for referral and review asks. |

New month-to-month customers churn 55% of the time; loyal two-year customers churn 3%. The
campaign should start where the first row is. The table is written to `reports/segments.csv`.

| | |
|---|---|
| ![ROC and PR curves](reports/figures/roc_pr_curve.png) | ![Profit by threshold](reports/figures/threshold_profit.png) |
| ![Confusion matrix](reports/figures/confusion_matrix.png) | ![Model comparison](reports/figures/model_comparison.png) |

![Permutation importance](reports/figures/permutation_importance.png)

The drivers match the domain: short tenure, new customers, high monthly charges and fibre
broadband raise churn; one and two year contracts lower it. Gender, streaming options and
payment method barely matter, which is what a reviewer should expect.

### SHAP explanations

SHAP values come from the underlying base model (a plain logistic regression), not from the
calibrated wrapper. SHAP explains the base model's log-odds; calibration is a monotone link
from log-odds to probability, so the sign and the order of the factors still hold for the
final probability. The global bar plot groups one-hot columns back to their original feature.

![SHAP summary](reports/figures/shap_summary.png)

Top global factors (mean absolute SHAP, log-odds): Internet service (0.842), Contract (0.645),
Customer tenure (0.540), Monthly charges (0.352), Average monthly charge (0.345). The single-
customer tab in the app shows the top 5 factors for one customer in plain English.

> **Note on the data.** Every number above comes from the IBM Telco Customer Churn (public
> copy, same dataset as Kaggle blastchar/telco-customer-churn): 7,043 customers, 26.5% churn.
> The file ships with the repository, so a fresh clone reproduces these numbers.

---

## Screenshots

![App screenshot 1](docs/img/app-single-customer.png)
![App screenshot 2](docs/img/app-model-card.png)

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train          # data -> CV -> calibration -> threshold -> report (~20 s)
python -m streamlit run app/streamlit_app.py
pytest -q                    # 53 tests
```

`make train`, `make app`, `make test` do the same if you have `make`.

The training run writes:

```
data/raw/customers.csv            dataset used for every number
artifacts/churn_model.joblib      pipeline + threshold + metadata
reports/metrics.json              all metrics, calibration, bands, budget, segments
reports/model_comparison.csv      cross-validation table
reports/sensitivity.csv           offer cost x saved revenue grid
reports/segments.csv              contract x tenure segments with actions
reports/figures/*.png             the plots shown above
```

Score a file from the command line:

```bash
python -m src.predict --input data/raw/customers.csv --output scores.csv
```

## The demo app

`app/streamlit_app.py` has three tabs:

1. **Single customer** — set the profile, get a probability, a risk band and a next action.
2. **Batch scoring** — upload a CSV (template included), see the risk mix, download results.
3. **Model card** — hold-out metrics, calibration curve and Brier score, the band table with
   real churn rates, the budget curve, the ±50% cost grid, the segment table, the CV table,
   plots and limits.

---

## Project structure

```
src/
  config.py      paths, schema constants, business assumptions (one source of truth)
  data.py        simulate / load / clean data, stratified split
  features.py    derived features + ColumnTransformer wrapped in a sklearn Pipeline
  evaluate.py    metrics, calibration, risk bands, budget, sensitivity, segments, plots
  explain.py     SHAP explanations for the base model, grouped back to features
  train.py       CV over 5 candidates, threshold selection, refit, save, report
  predict.py     ChurnPredictor wrapper used by the app and the CLI
app/
  streamlit_app.py
tests/
  test_data.py  test_features.py  test_predict.py  test_evaluate.py
reports/, artifacts/, data/raw/    generated output
```

## How it works

1. **Load and clean.** `TotalCharges` arrives as text with blanks for new customers, so it
   is coerced to a number; rows without tenure or monthly charge are dropped; the schema is
   validated with a clear error message.
2. **Split first.** Stratified 80/20 split, then everything else happens inside the training
   set only.
3. **Features.** `AvgMonthlyCharge`, `ChargeDelta` (current price vs historic average),
   `ServicesCount`, `IsNewCustomer`, `HasSupportBundle`. Numeric columns are median-imputed
   and scaled for linear models, categories are one-hot encoded with `handle_unknown="ignore"`.
4. **One pipeline object.** All preprocessing lives in `sklearn.Pipeline`, so the same object
   does CV, fitting and serving. Nothing is fitted on the test set — no leakage.
5. **Compare, then choose.** Five candidates under identical folds; the winner is picked on
   mean PR-AUC. Logistic Regression wins, which is common for tabular churn: the signal is
   mostly monotonic.
6. **Calibrate.** `class_weight="balanced"` gives good ranking but scores that are too high.
   The winner is wrapped in `CalibratedClassifierCV`; sigmoid and isotonic are both scored by
   out-of-fold Brier and the better one is kept. The saved model then reports real
   frequencies: 26.8% mean predicted against a 26.5% churn rate.
7. **Threshold by profit.** Calibrated out-of-fold probabilities are scored against the cost
   model (`offer_cost`, `remaining_months`, `retention_success_rate`). The threshold with the
   highest net profit is saved with the model, and the same probabilities set the band
   cut-offs (top 10% / next 20%).
8. **Report on the hold-out.** Metrics, calibration curve, band table, budget curve,
   sensitivity grid and segment table. Only then is the artifact written.

### Design decisions and why

| Decision | Reason |
|---|---|
| PR-AUC as the selection metric | Only 27% of customers churn; accuracy is misleading (the dummy scores 0.73 accuracy and predicts nothing). |
| Threshold selected on out-of-fold data | Selecting it on the test set would inflate the reported profit. |
| Cost model instead of F1 | F1 treats a wasted offer and a lost customer as equally bad; money does not. |
| `class_weight` plus calibration | Balanced weights raise recall; calibration puts the scores back on the real churn scale, so the profit maths uses honest numbers. |
| Quantile risk bands | The band sizes stay the same when the model or the churn rate changes, unlike fixed 0.3 / 0.6 cut-offs. |
| Cost assumptions swept ±50% | Shows a reviewer how much the threshold and the profit depend on numbers nobody knows exactly. |
| Single pipeline artifact | The saved file accepts a raw customer record; no separate preprocessing code to drift. |
| Permutation importance on encoded columns | Gives honest per-feature drop in PR-AUC; per-raw-column importances are ambiguous for one-hot features. |

---

## The data file

One file, exact name and place:

```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Data source: IBM Telco Customer Churn (public copy, same dataset as Kaggle
blastchar/telco-customer-churn). The file already ships in `data/raw/`, so no download is
needed. If you replace it, keep the file name and do not edit it.
The loader checks these names in order and takes the first one it finds:

1. `WA_Fn-UseC_-Telco-Customer-Churn.csv` (real dataset — preferred)
2. `telco_churn.csv` (any renamed copy)
3. `customers.csv` (simulated fallback, written by a first run with no data)

Then run `python -m src.train`. To point at another location, use
`python -m src.train --data path/to/file.csv`.

What the loader does with the real file: it strips whitespace from column names, converts
`TotalCharges` from text to a number (11 new customers have a blank value — it is filled
with monthly charges times tenure), validates the schema and the `Yes`/`No` target, and
drops rows without tenure or monthly charge. Facts of the dataset: 7,043 customers, 26.5%
churn, 42.7% churn on month-to-month contracts against 2.8% on two-year contracts, 41.9%
on fibre optic.

## Tests

53 tests, about 45 seconds:

- **data** — schema, reproducibility, realistic churn rate, direction of the signal,
  blank `TotalCharges` cleaning, missing-column error, stratified split;
- **features** — derived columns, input frame not mutated, unknown category survives
  encoding, encoded matrix has no NaN;
- **predict** — output contract, column validation, risk bands, artifact round-trip,
  profit arithmetic against hand calculation;
- **evaluate** — calibration against the naive baseline, band sizes and their churn rates,
  budget profit against hand arithmetic, the ±50% cost grid, segment table and actions;
- **explain** — name splitting and one-hot merging, grouped SHAP importance, top-n, local
  factors in plain English, plot file, predictor integration, model selection (tie, winner,
  dummy never wins);
- **profit** — profit formula against a hand-computed example, retention rate effect, zero
  retention, 27-row sensitivity grid.

CI runs the suite and a 3-fold training smoke test on every push.

## Business assumptions

The profit numbers depend on three numbers in `src/config.py`:

- **Offer cost** = 50 (discount, call-centre time, ...).
- **Saved months** = 12 (months of revenue a saved customer keeps paying).
- **Retention success rate** = 0.35 (share of contacted churners who accept and stay).

These are assumptions, not measurements. Change one and re-run `python -m src.train`: the
threshold moves. The sensitivity table and `reports/sensitivity.csv` show how the threshold
and profit change when each moves by ±50%.

## Limitations

- The data file ships with the repository. If you remove it, the pipeline falls back to a
  simulated dataset and the metrics change.
- Profit numbers depend on the three business assumptions in `src/config.py`. Change one and
  re-run: the threshold moves.
- Recall 0.87 with precision 0.47 is tuned for an offer that is cheap compared with a lost
  customer. A 75 offer moves the threshold from 0.20 to 0.32 and the contact list from 688 to
  512 customers.
- Permutation importance is global; SHAP covers single-customer reasons.
- No drift monitoring, no scheduled retraining, no feature store.

## Next steps

- Per-segment calibration: small segments such as new two-year customers have too few rows to
  trust their own curve.
- Survival model (time to churn) instead of a binary label.
- Retraining trigger on PR-AUC drift, and a champion/challenger comparison.

## Tech

Python 3.10+, pandas, NumPy, scikit-learn, matplotlib, shap, joblib, Streamlit, pytest, GitHub Actions.

## Author

Lalit Jangra — built as a portfolio project. Feedback and issues are welcome.
