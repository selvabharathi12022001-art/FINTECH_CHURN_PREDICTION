
import streamlit as st
import pandas as pd
import mysql.connector
import joblib
import altair as alt
import json
import os

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="FinTech Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# Load model and metadata
@st.cache_resource
def load_model():
    return joblib.load("churn_model.joblib")

model = load_model()

with open("model_metadata.json") as file:
    metadata = json.load(file)

# Load data from MySQL
@st.cache_data(ttl=300)
def load_data():

    connection = mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )

    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT c.*, r.churn_score,
                   r.risk_category,
                   r.predicted_churn,
                   r.data_split
            FROM customer_data c
            JOIN risk_predictions r
            ON c.customer_id = r.customer_id
        """)

        return pd.DataFrame(cursor.fetchall())

    finally:
        cursor.close()
        connection.close()

try:
    df = load_data()
except Exception:
    st.error("Unable to connect to MySQL. Check service and .env settings.")
    st.stop()

st.title("FinTech Customer Churn Analytics")

st.markdown(
    "Savings Account Dormancy and "
    "Customer Churn Prediction Using Machine Learning"
)

# Sidebar
st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Customer Overview",
        "Customer Behaviour",
        "Model Performance",
        "Risk Analysis",
        "Live Churn Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.success("MySQL Connected")

if st.sidebar.button("Refresh Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.write("Model:", metadata["best_model"])
st.sidebar.write("Threshold:", metadata["threshold"])

# PAGE 1 - Customer Overview
if page == "Customer Overview":

    st.header("Customer Overview")

    regions = st.multiselect(
        "Filter by Region",
        sorted(df["region"].unique()),
        default=sorted(df["region"].unique())
    )

    plans = st.multiselect(
        "Filter by App Plan",
        sorted(df["app_plan"].unique()),
        default=sorted(df["app_plan"].unique())
    )

    filtered = df[
        df["region"].isin(regions) &
        df["app_plan"].isin(plans)
    ]

    if filtered.empty:
        st.warning("No customers match the filters.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{len(filtered):,}")

    c2.metric(
        "Churn Customers",
        f"{int(filtered.churn_90d.sum()):,}"
    )

    c3.metric(
        "Retained Customers",
        f"{int((filtered.churn_90d == 0).sum()):,}"
    )

    c4.metric(
        "Churn Rate",
        f"{filtered.churn_90d.mean()*100:.2f}%"
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Churn Distribution")

        counts = filtered["churn_90d"].map({
            0: "Non-Churn",
            1: "Churn"
        }).value_counts()
        st.bar_chart(counts)

    with right:
        st.subheader("Churn Rate by Region")

        st.bar_chart(
            filtered.groupby("region")[
                "churn_90d"
            ].mean() * 100
        )

    st.subheader("Customer Data")
    st.dataframe(filtered.head(500))

# PAGE 2 - Customer Behaviour
elif page == "Customer Behaviour":

    st.header("Exploratory Data Analysis")

    charts = sorted(
        Path("outputs/eda").glob("*.png")
    )

    for i in range(0, len(charts), 2):

        columns = st.columns(2)

        for column, chart in zip(
            columns, charts[i:i+2]
        ):
            with column:
                st.image(str(chart))

    st.subheader("Customer Behaviour Summary")

    summary = pd.read_csv(
        "outputs/eda/customer_behaviour_summary.csv"
    )

    st.dataframe(summary)

    st.subheader("Key Findings")

    st.write("""
    - Churn customers have more failed payments.
    - Churn customers raise more support tickets.
    - Customers with shorter account tenure show
      higher churn.
    - Auto-save usage is lower among churn customers.
    """)

    st.caption(
        "These are observed associations, "
        "not proven causal relationships."
    )

# PAGE 3 - Model Performance
elif page == "Model Performance":

    st.header("Machine Learning Performance")

    st.success(
        f"Selected Model: {metadata['best_model']}"
    )

    metrics = metadata["test_metrics"]

    cols = st.columns(3)

    cols[0].metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    cols[1].metric(
        "Precision",
        f"{metrics['Precision']:.2%}"
    )

    cols[2].metric(
        "Recall",
        f"{metrics['Recall']:.2%}"
    )

    cols = st.columns(3)

    cols[0].metric(
        "F1 Score",
        f"{metrics['F1']:.2%}"
    )

    cols[1].metric(
        "ROC-AUC",
        f"{metrics['ROC_AUC']:.4f}"
    )

    cols[2].metric(
        "Average Precision",
        f"{metrics['PR_AUC_AP']:.4f}"
    )

    st.subheader("Validation Model Comparison")

    comparison = pd.read_csv(
        "outputs/models/model_comparison.csv"
    )

    st.dataframe(comparison.round(4))

    charts = [
        "model_comparison.png",
        "confusion_matrix.png",
        "roc_curve.png",
        "precision_recall_curve.png"
    ]

    for i in range(0, len(charts), 2):

        columns = st.columns(2)

        for column, chart in zip(
            columns, charts[i:i+2]
        ):
            with column:
                st.image(
                    f"outputs/models/{chart}"
                )

    st.warning(
        "Accuracy alone is insufficient because "
        "the dataset contains only 5% churn customers."
    )

# PAGE 4 - Risk Analysis
elif page == "Risk Analysis":

    st.header("Customer Risk Analysis")

    counts = df["risk_category"].value_counts()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Low Risk",
        f"{counts.get('Low', 0):,}"
    )

    c2.metric(
        "Medium Risk",
        f"{counts.get('Medium', 0):,}"
    )

    c3.metric(
        "High Risk",
        f"{counts.get('High', 0):,}"
    )

    risk_chart = counts.rename_axis(
        "Risk Category"
    ).reset_index(name="Customers")

    chart = alt.Chart(risk_chart).mark_bar().encode(
        x=alt.X("Risk Category:N",
                sort=["Low", "Medium", "High"]),
        y=alt.Y("Customers:Q",
                scale=alt.Scale(zero=True)),
        color=alt.Color(
            "Risk Category:N",
            scale=alt.Scale(
                domain=["Low", "Medium", "High"],
                range=["#22c55e", "#eab308", "#ef4444"]
            ),
            legend=None
        ),
        tooltip=["Risk Category", "Customers"]
    ).properties(height=350)

    st.altair_chart(chart, use_container_width=True)

    risk = st.selectbox(
        "Select Risk Category",
        ["All", "High", "Medium", "Low"]
    )

    selected = df if risk == "All" else df[
        df["risk_category"] == risk
    ]

    st.dataframe(
        selected[
            [
                "customer_id",
                "region",
                "churn_score",
                "risk_category",
                "data_split"
            ]
        ].sort_values(
            "churn_score", ascending=False
        ).head(1000)
    )

    st.download_button(
        "Download Risk Report",
        selected.to_csv(index=False),
        "customer_risk_report.csv",
        "text/csv"
    )

    st.subheader("Retention Recommendations")

    st.error("High Risk: Priority customer follow-up.")
    st.warning("Medium Risk: Engagement reminders.")
    st.success("Low Risk: Regular loyalty programmes.")

    st.caption(
        "Risk scores are uncalibrated. This report "
        "includes training, validation and test records."
    )

# PAGE 5 - Live Prediction
elif page == "Live Churn Prediction":

    st.header("Predict Customer Churn")

    with st.form("prediction_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            age = st.number_input(
                "Age", 18, 100, 35
            )

            region = st.selectbox(
                "Region",
                sorted(df.region.unique())
            )

            employment = st.selectbox(
                "Employment Type",
                sorted(df.employment_type.unique())
            )

            income = st.number_input(
                "Annual Income (INR)",
                min_value=0.0,
                value=60000.0
            )

            tenure = st.number_input(
                "Account Tenure (Months)",
                1, 1200, 24
            )

        with c2:

            plan = st.selectbox(
                "App Plan",
                sorted(df.app_plan.unique())
            )

            segment = st.selectbox(
                "Existing Risk Segment",
                sorted(df.risk_segment.unique())
            )

            transactions = st.number_input(
                "Monthly Transactions",
                0, 10000, 8
            )

            spend = st.number_input(
                "Monthly Spend (INR)",
                min_value=0.0,
                value=800.0
            )

            balance = st.number_input(
                "Average Balance (INR)",
                value=9000.0
            )

        with c3:

            failed = st.number_input(
                "Failed Payments (6 Months)",
                0, 10000, 0
            )

            tickets = st.number_input(
                "Support Tickets (6 Months)",
                0, 10000, 0
            )

            login = st.number_input(
                "Days Since Last Login",
                0, 36500, 10
            )

            goal = st.selectbox(
                "Savings Goal", ["Yes", "No"]
            )

            auto_save = st.selectbox(
                "Auto Save Enabled", ["Yes", "No"]
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk"
        )

    if submitted:

        customer = pd.DataFrame([{
            "age": age,
            "region": region,
            "employment_type": employment,
            "annual_income_inr": income,
            "account_tenure_months": tenure,
            "app_plan": plan,
            "risk_segment": segment,
            "monthly_transactions": transactions,
            "monthly_spend_inr": spend,
            "average_balance_inr": balance,
            "failed_payments_6m": failed,
            "support_tickets_6m": tickets,
            "days_since_last_login": login,
            "has_savings_goal": int(goal == "Yes"),
            "auto_save_enabled": int(auto_save == "Yes")
        }])

        customer = customer[metadata["features"]]

        score = float(
            model.predict_proba(customer)[0, 1]
        )

        st.metric("Churn Risk Score", f"{score:.4f}")

        st.progress(score)

        if score >= metadata["high_threshold"]:

            st.error("HIGH RISK - Predicted Churn")
            st.write("Action: Priority customer follow-up.")

        elif score >= metadata["medium_threshold"]:

            st.warning("MEDIUM RISK - Predicted Non-Churn")
            st.write("Action: Improve customer engagement.")

        else:

            st.success("LOW RISK - Predicted Non-Churn")
            st.write("Action: Maintain regular engagement.")

        st.caption(
            "This score is not a calibrated probability. "
            "Predictions are for educational purposes."
        )

st.divider()

st.caption(
    "FinTech Customer Churn Prediction | "
    "Project by Selvabharathi"
)
