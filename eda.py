
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv("data/cleaned_dataset.csv")

# Create output folder
output = Path("outputs/eda")
output.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df["Churn_Status"] = df["churn_90d"].map({
    0: "Non-Churn",
    1: "Churn"
})

def save_chart(filename, title):
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output / filename, dpi=150)
    plt.close()
    print(f"Saved: {filename}")

# 1. Churn Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Churn_Status")
save_chart("01_churn_distribution.png",
           "Customer Churn Distribution")

# 2. Age Distribution
plt.figure(figsize=(10, 5))
sns.histplot(
    data=df, x="age",
    hue="Churn_Status",
    stat="density", common_norm=False,
    bins=30
)
save_chart("02_age_distribution.png",
           "Age Distribution by Churn")

# Function for category-wise churn rate
def churn_rate_chart(column, filename, title):
    rates = (
        df.groupby(column)["churn_90d"]
        .mean().mul(100)
        .sort_values(ascending=False)
        .reset_index(name="Churn Rate")
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=rates,
        x=column, y="Churn Rate"
    )
    plt.xticks(rotation=25)
    plt.ylabel("Churn Rate (%)")
    save_chart(filename, title)

# 3. Region-wise Churn
churn_rate_chart(
    "region",
    "03_region_churn.png",
    "Churn Rate by Region"
)

# 4. Employment-wise Churn
churn_rate_chart(
    "employment_type",
    "04_employment_churn.png",
    "Churn Rate by Employment Type"
)

# 5. App Plan-wise Churn
churn_rate_chart(
    "app_plan",
    "05_app_plan_churn.png",
    "Churn Rate by App Plan"
)

# 6. Account Balance vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Churn_Status",
    y="average_balance_inr"
)
save_chart("06_balance_churn.png",
           "Average Balance vs Churn")

# 7. Failed Payments vs Churn
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="Churn_Status",
    y="failed_payments_6m",
    errorbar=None
)
save_chart("07_failed_payments.png",
           "Average Failed Payments vs Churn")

# 8. Last Login vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Churn_Status",
    y="days_since_last_login"
)
save_chart("08_login_churn.png",
           "Days Since Last Login vs Churn")

# 9. Auto Save vs Churn
churn_rate_chart(
    "auto_save_enabled",
    "09_auto_save_churn.png",
    "Auto Save Status vs Churn"
)

# 10. Correlation Heatmap
plt.figure(figsize=(14, 10))

numeric_df = df.select_dtypes(
    include="number"
).drop(columns=["customer_id"], errors="ignore")

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

save_chart("10_correlation_heatmap.png",
           "Feature Correlation Heatmap")

# Customer behaviour summary
summary = df.groupby("Churn_Status")[
    [
        "age",
        "annual_income_inr",
        "account_tenure_months",
        "monthly_transactions",
        "monthly_spend_inr",
        "average_balance_inr",
        "failed_payments_6m",
        "support_tickets_6m",
        "days_since_last_login",
        "has_savings_goal",
        "auto_save_enabled"
    ]
].mean().round(2)

print("\nCustomer Behaviour Summary:")
print(summary.T)

summary.to_csv(output / "customer_behaviour_summary.csv")

print("\nOverall Churn Rate:",
      round(df["churn_90d"].mean() * 100, 2), "%")

print("\nEDA Completed Successfully!")
print("All charts saved in outputs/eda/")
