
import pandas as pd
import mysql.connector
import os
from dotenv import load_dotenv

load_dotenv()

# Load CSV files
customers = pd.read_csv(
    "data/cleaned_dataset.csv",
    dtype={"customer_id": str}
)

predictions = pd.read_csv(
    "data/risk_predictions.csv",
    dtype={"customer_id": str}
)

# Connect to MySQL
connection = mysql.connector.connect(
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT", "3306")),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    database=os.getenv("DB_NAME")
)

cursor = connection.cursor()

print("MySQL Connection Successful!")

# Create customer table
cursor.execute("""
CREATE TABLE IF NOT EXISTS customer_data (
    customer_id VARCHAR(100) PRIMARY KEY,
    age DOUBLE,
    region VARCHAR(100),
    employment_type VARCHAR(100),
    annual_income_inr DOUBLE,
    account_tenure_months DOUBLE,
    app_plan VARCHAR(100),
    risk_segment VARCHAR(100),
    monthly_transactions DOUBLE,
    monthly_spend_inr DOUBLE,
    average_balance_inr DOUBLE,
    failed_payments_6m DOUBLE,
    support_tickets_6m DOUBLE,
    days_since_last_login DOUBLE,
    has_savings_goal TINYINT,
    auto_save_enabled TINYINT,
    churn_90d TINYINT
)
""")

# Create prediction table
cursor.execute("""
CREATE TABLE IF NOT EXISTS risk_predictions (
    customer_id VARCHAR(100) PRIMARY KEY,
    actual_churn TINYINT,
    churn_score DOUBLE,
    risk_category VARCHAR(20),
    predicted_churn TINYINT,
    data_split VARCHAR(20),
    FOREIGN KEY (customer_id)
        REFERENCES customer_data(customer_id)
)
""")

print("Tables Created Successfully!")

# Function to insert records in batches
def insert_data(df, table_name):

    columns = ", ".join(
        f"`{col}`" for col in df.columns
    )

    placeholders = ", ".join(
        ["%s"] * len(df.columns)
    )

    query = (
        f"INSERT INTO {table_name} "
        f"({columns}) VALUES ({placeholders})"
    )

    records = list(
        df.itertuples(index=False, name=None)
    )

    batch_size = 5000

    for i in range(0, len(records), batch_size):

        batch = records[i:i + batch_size]

        cursor.executemany(query, batch)

        print(
            f"{table_name}: "
            f"{min(i + batch_size, len(records))}"
            f"/{len(records)} records loaded"
        )

try:
    # Refresh only the two FinTech tables
    cursor.execute("DELETE FROM risk_predictions")
    cursor.execute("DELETE FROM customer_data")

    # Load customer data first
    insert_data(customers, "customer_data")

    # Load prediction data
    insert_data(predictions, "risk_predictions")

    connection.commit()

    # Verify customer count
    cursor.execute(
        "SELECT COUNT(*) FROM customer_data"
    )
    print("\nTotal Customers:", cursor.fetchone()[0])

    # Verify prediction count
    cursor.execute(
        "SELECT COUNT(*) FROM risk_predictions"
    )
    print("Total Predictions:", cursor.fetchone()[0])

    # Verify churn distribution
    cursor.execute("""
        SELECT churn_90d, COUNT(*)
        FROM customer_data
        GROUP BY churn_90d
    """)

    print("\nChurn Distribution:")

    for row in cursor.fetchall():
        print(row)

    # Verify risk distribution
    cursor.execute("""
        SELECT risk_category, COUNT(*)
        FROM risk_predictions
        GROUP BY risk_category
    """)

    print("\nRisk Distribution:")

    for row in cursor.fetchall():
        print(row)

    print("\nMYSQL DATA LOADING COMPLETED!")

except Exception as error:
    connection.rollback()
    print("Error:", error)
    raise

finally:
    cursor.close()
    connection.close()
