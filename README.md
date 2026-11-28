# Credit Risk, Underwriting & Early Warning System (EWS) Platform

An end-to-end quantitative credit risk analytics, automated loan underwriting, risk-based interest rate pricing, and behavioral Early Warning System (EWS) platform built on historical **LendingClub** loan portfolio data.

![Model Evaluation Charts](assets/model_evaluation_charts.png)

## Key Capabilities
1. **Executive Portfolio Overview:** Interactive multi-year credit disbursement trends, grade-level default rate diagnostics (`A–G`), and Out-of-Time validation benchmarks comparing Logistic Regression Scorecard vs. Optuna-Tuned LightGBM.
2. **Origination Underwriting & Amortization Simulator:** Real-time Probability of Default (PD) scoring (33 pure origination features, zero post-loan leakage), Log-Odds Credit Score conversion (`300–850`), Risk-Based Interest Rate Pricing, automated credit policy decisioning (`APPROVED` / `REVIEW` / `REJECTED`), and full monthly principal-vs-interest amortization schedule export.
3. **Behavioral Early Warning System (EWS) & Drift Governance:** Recall-guarded (`Recall >= 99.5%`) delinquency detection across active loans, interactive risk threshold tuning, Population Stability Index (PSI) drift monitoring, and prioritized collection watchlists (`Red` / `Amber` / `Green`).

## Out-of-Time Validation Highlights
- **Algorithm:** Optuna-Tuned LightGBM (50 trials, GPU-accelerated) vs. Logistic Regression Scorecard Baseline
- **ROC-AUC:** `0.9960` | **PR-AUC:** `0.9885` | **KS Statistic:** `0.935`
- **Recall-Guarded Thresholding:** Captures `99.54%` of actual defaults (`58,322` TP vs. only `271` FN)

## Repository Structure
```text
├── app/
│   ├── ews_features.py           # Stateless feature engineering pipeline
│   └── streamlit_app.py          # Interactive Executive Claymorphism dashboard
├── assets/
│   └── model_evaluation_charts.png
├── data/
│   └── processed/
│       ├── active_loans_ews.parquet
│       └── portfolio_summary.parquet
├── models/
│   └── credit_risk_engine.pkl    # Trained PD, EWS, & Risk-Based Pricing models
├── notebooks/
│   ├── 01_credit_eda_feature_eng.ipynb
│   └── 02_scorecard_ml_ews_model.ipynb
├── .gitignore
└── requirements.txt