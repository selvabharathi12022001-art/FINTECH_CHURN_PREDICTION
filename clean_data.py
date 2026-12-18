
import pandas as pd
import numpy as np
from pathlib import Path

# Load dataset
df = pd.read_csv("data/dataset.csv")

print("Original Shape:", df.shape)
print("Original Missing Values:", df.isnull().sum().sum())

# 1. Remove duplicate records
duplicates = df.duplicated().sum()
df = df.drop_duplicates()

print("\nDuplicates Removed:", duplicates)

# 2. Validate customer ID and target
df = df.dropna(subset=["customer_id", "churn_90d"])

df = df[df["churn_90d"].isin([0, 1])].copy()

if df["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs found")

# 3. Correct abnormal age values
invalid_age = (df["age"] < 18) | (df["age"] > 100)

print("Abnormal Age Records:", invalid_age.sum())

df.loc[invalid_age, "age"] = np.nan

# 4. Validate non-negative columns
non_negative_cols = [
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login"
]

for col in non_negative_cols:
    df.loc[df[col] < 0, col] = np.nan

# 5. Validate binary columns
for col in ["has_savings_goal", "auto_save_enabled"]:
    df.loc[~df[col].isin([0, 1]), col] = np.nan

# 6. Standardize categorical values
categorical_cols = [
    "region",
    "employment_type",
    "app_plan",
    "risk_segment"
]

for col in categorical_cols:
    df[col] = df[col].astype("string").str.strip()
    df[col] = df[col].replace("", pd.NA)

# 7. Save validated data for ML training
# Missing values will be handled inside ML pipelines
df.to_csv("data/validated_dataset.csv", index=False)

# 8. Handle missing values for EDA and dashboard
cleaned = df.copy()

numerical_cols = cleaned.select_dtypes(
    include="number"
).columns.drop(
    ["customer_id", "churn_90d"], errors="ignore"
)

for col in numerical_cols:
    cleaned[col] = cleaned[col].fillna(
        cleaned[col].median()
    )

for col in categorical_cols:
    cleaned[col] = cleaned[col].fillna(
        cleaned[col].mode().iloc[0]
    )

# 9. Outlier detection using IQR
print("\nIQR Outlier Analysis:")

outlier_results = []

for col in numerical_cols:
    q1 = cleaned[col].quantile(0.25)
    q3 = cleaned[col].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = (
        (cleaned[col] < lower) |
        (cleaned[col] > upper)
    ).sum()

    print(f"{col}: {count} outliers")

    outlier_results.append({
        "column": col,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": count
    })

# 10. Save cleaned dataset and outlier report
Path("outputs").mkdir(exist_ok=True)

pd.DataFrame(outlier_results).to_csv(
    "outputs/outlier_report.csv", index=False
)

cleaned.to_csv(
    "data/cleaned_dataset.csv", index=False
)

# 11. Final verification
print("\nFinal Shape:", cleaned.shape)
print("Remaining Missing Values:",
      cleaned.isnull().sum().sum())
print("Remaining Duplicates:",
      cleaned.duplicated().sum())

print("\nChurn Distribution:")
print(cleaned["churn_90d"].value_counts())

print("\nData Cleaning Completed Successfully!")
