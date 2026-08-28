# Sales Forecasting by SKU — Daily Demand Prediction for E-Commerce Inventory Planning
 
Forecasting daily sales quantity per SKU for an e-commerce company using a **global LightGBM model**, with **SHAP explainability** for business stakeholders. Built as Project 2 of the UniGap Data Analytics program (DAC_K45).
 
> **TL;DR:** LightGBM achieves **WAPE 53.1%** on a 7-week holdout covering the year-end sale season — a **~17% improvement over the strongest fair naive baseline** — and the project's key insight came not from the model, but from the data: the dataset turned out to have a hidden every-other-day structure that silently breaks standard baselines and would have invalidated the headline results if left undetected.
 
## Business Problem
 
An e-commerce company forecasts product demand based on operator experience, leading to stockouts on best-sellers (lost revenue), excess inventory on slow movers (holding costs), and unreliable purchasing plans. The goal is a system that predicts **units sold per SKU per day** — `(Date, SKU) → qty` — and can **explain its predictions** to the commercial team.
 
## Data
 
~48K transaction rows covering **676 SKUs across 6 sales channels** (Jan 2021 – Jan 2022), with quantity, revenue, COGS, and MOQ per SKU-channel-date. Raw data is aggregated to the (date, SKU) grain to match the forecasting target.
 
### Key finding: the data is not actually daily
 
Profiling the date column revealed that records exist only **every other day** — 184 distinct dates across a 367-day span, with every gap between consecutive dates equal to exactly 2 days (no exceptions):
 
```python
pd.Series(np.sort(df.date.unique())).diff().dt.days.value_counts()
# 2 days → 183 times. Every single gap.
```
 
This single check reshaped the entire evaluation:
 
- Filling a daily calendar grid with zeros creates **structural zeros** (days with no data at all) rather than true "no-sale" days.
- The textbook **seasonal-naive baseline (lag-7) is structurally broken**: a 7-day lag lands on the opposite parity, so it predicts ~0 on sale days and positive volume on empty days. Its WAPE of **1.995 ≈ 2.0 is the mathematical signature of perfectly anti-aligned predictions** — not of a "weak" baseline.
- Fair comparison requires **parity-preserving baselines** (lag-2 = most recent observed day, lag-14 = same weekday two weeks back).
In production, this is the point where you stop and ask the data owner whether the cadence reflects a 2-day shipping cycle or an export artifact — the answer changes whether the right forecasting unit is a calendar day or a 2-day period.
 
## Approach
 
**One global LightGBM model** trained across all SKUs, rather than per-SKU models (ARIMA/Prophet). Sparse and short-history SKUs borrow statistical strength from the pool (cross-learning), there is a single model to maintain, and tree ensembles support fast, exact SHAP via `TreeExplainer`.
 
**Features (leakage-safe):** lags (1, 2, 3, 7, 14, 28), rolling mean/std over 7/14/28 days — computed per SKU with `shift(1)` *before* rolling so the window never includes the current day — calendar features (day-of-week, month, week-of-year, month start/end), SKU identity as a native categorical, days-since-launch, 28-day non-zero rate, and log(MOQ).
 
**Time-based split** (never random for time series): train through 2021-09-30, validation to 2021-11-14 (early stopping only), test 2021-11-15 → 2022-01-02. The test window deliberately contains Black Friday and Christmas — the hardest period to forecast — so reported metrics are conservative.
 
**Objective `regression_l1` (MAE)** instead of the default L2, for two reasons: the target is heavily right-skewed with spike days (L1 is robust to them), and L1 keeps SHAP values in **actual product units** ("last week's sales added +42 units to this prediction") rather than the log-scale a Tweedie objective would impose — a deliberate trade-off in favor of business explainability.
 
**Metric: WAPE** (Σ|error| / Σ|actual|) — the retail-standard choice. It handles zero-quantity days where MAPE is undefined, and it volume-weights errors, matching business priorities: a miss on a best-seller costs more than a miss on a slow mover.
 
## Results
 
| Model | WAPE (test) | MAE |
|---|---|---|
| **LightGBM** | **0.531** | **38.1** |
| Naive lag-14 (weekly, parity-preserving) | 0.637 | 45.7 |
| Naive lag-2 (last observed day) | 0.673 | 48.3 |
| Moving average (7d) | 1.282 | 91.9 |
| Seasonal naive (lag-7) | 1.995 | 143.1 |
 
Against the strongest *fair* baseline (lag-14), LightGBM improves WAPE by **~17%**. Against the broken lag-7 baseline the improvement looks like 73% — a number this project explicitly declines to headline, because it measures the data's hidden cadence, not the model's skill.
 
**Per-SKU performance is uneven, and the README says so:** median per-SKU WAPE is 0.78 (p25 = 0.58, p75 = 1.01), and roughly 30% of SKUs score WAPE ≥ 1 — for those sparse SKUs the model is no better than predicting zero. The aggregate 53.1% is carried by high-volume SKUs (consistent with WAPE's weighting and with business priorities). A production rollout should segment: model-driven forecasts for A/B-class SKUs, simple rules for the sparse C-class tail.
 
## Explainability (SHAP)
 
Three reporting layers for the commercial team, all in product units:
 
1. **Global** (bar + beeswarm): the model relies most on each SKU's own recent sales level (rolling means, recent lags) — the same signals a good operator uses, applied consistently across hundreds of SKUs daily.
2. **Dependence plots**: *how* a feature moves predictions (e.g., day-of-week effect in ± units).
3. **Local waterfall**: answers "why is the system telling me to reorder this much?" for any single prediction.
## Limitations (stated plainly)
 
1. **2-day data cadence is unexplained** — needs confirmation from the data owner; it may change the correct forecasting unit.
2. **Sales ≠ demand**: zero sales can mean no demand *or* stockout (demand censoring); inventory data would be needed to separate them.
3. **No promotion/price/campaign features** — the model under-predicts big sale days; this is the highest-value next feature.
4. **~1 year of history** — yearly seasonality is seen only once, and it sits entirely in the test window.
5. **Cold start**: new SKUs lack 28-day history for lag features and need a fallback (category average or similar-SKU proxy).
6. **Test WAPE is one-step-ahead**: multi-day forecasts are recursive (lags fed from predictions), so production error grows with horizon.
## Repository Structure & How to Run
 
```
├── sales_forecasting_skus.ipynb   # Full pipeline: EDA → features → baselines → LightGBM → SHAP → forecast
├── forecast_output.csv            # Sample 7-day forecast in the required (Date, SKU, qty) format
└── README.md
```
 
Runs top-to-bottom in Google Colab. Dependencies: `pandas`, `numpy`, `lightgbm`, `shap`, `scikit-learn`, `matplotlib`. Place `data.csv` in the working directory (dataset not included in this repo).
 
## Future Work
 
Re-model at the true 2-day cadence and compare; backtest recursive forecasts by horizon (7/14/30 steps) to measure error accumulation; add price/promotion features; benchmark a Tweedie objective; hyperparameter tuning (Optuna) with multi-fold time-series CV; quantile regression (P50/P90) to support safety-stock decisions instead of point forecasts only.
 
---
 
## 👤 Author

**Khoa (David) Tran**
Data Analyst | SQL · BigQuery · Power BI · Python 
[LinkedIn](https://www.linkedin.com/in/khoatran-da) · [GitHub](https://github.com/David277353)

---

*Feedback welcome — feel free to open an issue or reach out directly.*
