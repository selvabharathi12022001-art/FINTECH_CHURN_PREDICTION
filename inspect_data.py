import pandas as pd

# Replace 'your_file_name.csv' with the exact CSV file inside your 'data' folder
df = pd.read_csv("data/dataset.csv")

print("Shape (rows, columns):", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nData types and non-null counts:")
print(df.info())

print("\nMissing values per column (all rows):")
print(df.isnull().sum())

print("\nSummary stats for numeric columns (all rows):")
print(df.describe().T[["count", "mean", "std", "min", "max"]])

print("\nUnique values per column:")
for col in df.columns:
  print(f"{col}: {df[col].nunique(dropna=False)} unique")