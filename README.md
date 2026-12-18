# FinTech Savings Account Dormancy & Customer Churn Prediction

## Problem Statement
Digital banking and FinTech platforms face ongoing revenue and engagement loss when savings account holders gradually reduce their activity and churn within 90 days (`churn_90d`). Identifying at-risk customers *before* they become dormant enables targeted retention campaigns, proactive support resolution, and automated savings nudges.

## Dataset Overview
- **Records & Features:** 100,000 customer records across 17 columns (`customer_id`, demographics, account plan, balances, transactions, payment failures, support tickets, login recency, savings features, and target `churn_90d`).
- **Class Distribution:** `95,000` retained (`0`) vs. `5,000` churned (`1`) — a **5.00% overall churn rate**.

## Key EDA Insights
- **Payment & Support Friction:** Churned customers average **0.87 failed payments** (vs. **0.35** for active users) and **0.99 support tickets** (vs. **0.55** for active users).
- **Tenure & Engagement:** Churned users have shorter average account tenure (**27.41 months** vs. **36.94 months**), longer gaps since last login (**12.92 days** vs. **11.03 days**), and lower `auto_save_enabled` adoption (**27%** vs. **36%**).

## Machine Learning Pipeline & Model Comparison
- **Preprocessing:** Dropped `customer_id`, applied an **80/20 stratified train-test split**, scaled numerical features with `StandardScaler`, and encoded categorical features with `OneHotEncoder` inside a `ColumnTransformer` pipeline.
- **Models Evaluated (Test Set):**
  | Model | ROC-AUC | PR-AUC |
  | :--- | :---: | :---: |
  | **Logistic Regression (Selected)** | **0.7388** | **0.1665** |
  | Random Forest Classifier | 0.7052 | 0.1553 |
  | Extra Trees Classifier | 0.7032 | 0.1566 |
- **Threshold Tuning:** Selected a probability threshold of **0.75** on validation data, achieving **22.77% precision**, **25.30% recall**, and **23.97% F1-score** on the minority churn class, and exported customer-level risk scores to `data/risk_predictions.csv`.

## Business Recommendations
1. **Proactive Payment Recovery:** Trigger automated retry flows and payment-method alerts immediately after a failed transaction.
2. **High-Touch Support Follow-Up:** Prioritize outreach for accounts logging multiple support tickets within 6 months.
3. **Auto-Save & Goal Onboarding:** Incentivize new accounts (<12 months tenure) to enable `auto_save_enabled` and set a savings goal to increase retention.

## Project Structure & How to Run
- `inspect_data.py` — Initial schema, shape, and null inspection
- `clean_data.py` — Data cleaning, missing-value handling, and outlier checks (`data/cleaned_dataset.csv`)
- `eda.py` — Churn rate analysis and visualizations (`eda_churn_distribution.png`, `eda_login_vs_churn.png`)
- `train_model.py` — Model comparison, threshold optimization, model serialization (`churn_model.joblib`), and risk report export (`data/risk_predictions.csv`)
- `app.py` — Interactive Streamlit web application for real-time churn risk scoring

### Run the Streamlit App
```bash
streamlit run app.py
