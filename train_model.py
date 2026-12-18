
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

# 1. Load validated dataset
df = pd.read_csv("data/validated_dataset.csv")

output = Path("outputs/models")
output.mkdir(parents=True, exist_ok=True)

# 2. Feature selection
X = df.drop(columns=["customer_id", "churn_90d"])
y = df["churn_90d"].astype(int)

categorical_cols = [
    "region",
    "employment_type",
    "app_plan",
    "risk_segment"
]

numerical_cols = [
    col for col in X.columns
    if col not in categorical_cols
]

print("Total Features:", X.shape[1])

# 3. Stratified train-test split
X_train_full, X_test, y_train_full, y_test = (
    train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

# Separate validation dataset
X_train, X_val, y_train, y_val = (
    train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=42,
        stratify=y_train_full
    )
)

print("Training Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))

# 4. Preprocessing pipelines
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# 5. Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# 6. Evaluation function
def evaluate(y_true, scores, threshold=0.5):

    predictions = (scores >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_true, scores
        ),
        "PR_AUC_AP": average_precision_score(
            y_true, scores
        )
    }

# 7. Train and compare models on validation data
results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    scores = pipeline.predict_proba(X_val)[:, 1]

    metrics = evaluate(y_val, scores)

    results.append({
        "Model": name,
        **metrics
    })

    trained_models[name] = pipeline

    print(metrics)

# 8. Model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "PR_AUC_AP", ascending=False
)

results_df.to_csv(
    output / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON - VALIDATION")
print(results_df.round(4).to_string(index=False))

# Select best model using Average Precision
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

print("\nBest Model:", best_name)

# 9. Threshold optimization on validation data
val_scores = best_model.predict_proba(X_val)[:, 1]

threshold_results = []

for threshold in np.arange(0.05, 0.96, 0.01):

    metrics = evaluate(
        y_val, val_scores, threshold
    )

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        **metrics
    })

threshold_df = pd.DataFrame(threshold_results)

best_row = threshold_df.loc[
    threshold_df["F1"].idxmax()
]

best_threshold = float(best_row["Threshold"])

threshold_df.to_csv(
    output / "threshold_analysis.csv",
    index=False
)

print("\nOptimal Threshold:", best_threshold)
print("Validation F1:", round(best_row["F1"], 4))

# 10. Final evaluation on unseen test data
test_scores = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_scores >= best_threshold
).astype(int)

test_metrics = evaluate(
    y_test, test_scores, best_threshold
)

print("\nFINAL TEST RESULTS")

for key, value in test_metrics.items():
    print(f"{key}: {value:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test, test_predictions, zero_division=0
))

pd.DataFrame([test_metrics]).to_csv(
    output / "final_test_metrics.csv",
    index=False
)

# 11. Confusion matrix
cm = confusion_matrix(y_test, test_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non-Churn", "Churn"],
    yticklabels=["Non-Churn", "Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(output / "confusion_matrix.png", dpi=150)
plt.close()

# 12. ROC curve
fpr, tpr, _ = roc_curve(y_test, test_scores)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=best_name)
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(output / "roc_curve.png", dpi=150)
plt.close()

# 13. Precision-recall curve
precision, recall, _ = precision_recall_curve(
    y_test, test_scores
)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision)
plt.axhline(y_test.mean(), linestyle="--")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.tight_layout()
plt.savefig(output / "precision_recall_curve.png", dpi=150)
plt.close()

# 14. Model comparison chart
results_df.set_index("Model")[
    ["ROC_AUC", "PR_AUC_AP", "F1"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Validation Model Comparison")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(output / "model_comparison.png", dpi=150)
plt.close()

# 15. Customer risk scoring
all_scores = best_model.predict_proba(X)[:, 1]

high_threshold = best_threshold
medium_threshold = best_threshold / 2

risk_df = pd.DataFrame({
    "customer_id": df["customer_id"],
    "actual_churn": y,
    "churn_score": all_scores
})

risk_df["risk_category"] = np.select(
    [
        all_scores >= high_threshold,
        all_scores >= medium_threshold
    ],
    ["High", "Medium"],
    default="Low"
)

risk_df["predicted_churn"] = (
    all_scores >= best_threshold
).astype(int)

risk_df["data_split"] = "Training"
risk_df.loc[X_val.index, "data_split"] = "Validation"
risk_df.loc[X_test.index, "data_split"] = "Test"

risk_df.to_csv(
    "data/risk_predictions.csv",
    index=False
)

print("\nCustomer Risk Distribution:")
print(risk_df["risk_category"].value_counts())

# 16. Save trained model
joblib.dump(best_model, "churn_model.joblib")

# Save metadata for Streamlit dashboard
metadata = {
    "best_model": best_name,
    "threshold": best_threshold,
    "high_threshold": high_threshold,
    "medium_threshold": medium_threshold,
    "features": X.columns.tolist(),
    "test_metrics": test_metrics,
    "score_type": "Uncalibrated churn score",
    "selection_metric": "Average Precision"
}

with open("model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\nModel saved: churn_model.joblib")
print("Metadata saved: model_metadata.json")
print("Risk predictions saved successfully!")
print("\nML TRAINING COMPLETED SUCCESSFULLY!")
