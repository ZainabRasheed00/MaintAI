import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Basic information
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

print("\nFailure Percentage:")
print(df["Machine failure"].value_counts(normalize=True) * 100)

# Machine failure visualization

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Machine failure"
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Machines")

plt.savefig("data/failure_distribution.png")
plt.show()


# Failure type analysis

failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

failure_counts = df[failure_columns].sum().sort_values(
    ascending=False
)

print("\nFailure Type Counts:")
print(failure_counts)

# Visualize failure types

plt.figure(figsize=(9, 5))

sns.barplot(
    x=failure_counts.index,
    y=failure_counts.values
)

plt.title("Machine Failure Types")
plt.xlabel("Failure Type")
plt.ylabel("Number of Cases")

plt.savefig("data/failure_types.png")
plt.show()


# Compare sensor readings by machine failure

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print("\nAverage Sensor Readings by Machine Failure:")
print(
    df.groupby("Machine failure")[sensor_columns]
    .mean()
    .round(2)
    .to_string()
)

# Sensor analysis using boxplots

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes = axes.flatten()

for i, column in enumerate(sensor_columns):
    sns.boxplot(
        data=df,
        x="Machine failure",
        y=column,
        ax=axes[i]
    )

    axes[i].set_title(column)
    axes[i].set_xlabel("Machine Failure (0 = Normal, 1 = Failed)")

# Remove the unused sixth plot
fig.delaxes(axes[5])

plt.suptitle("Sensor Readings: Normal vs Failed Machines")
plt.tight_layout()

plt.savefig("data/sensor_boxplots.png")
plt.show()


# Correlation analysis

correlation_columns = sensor_columns + ["Machine failure"]

correlation_matrix = df[correlation_columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Sensor Features Correlation Heatmap")
plt.tight_layout()

plt.savefig("data/correlation_heatmap.png")
plt.show()

from sklearn.model_selection import train_test_split

# Remove unnecessary columns
X = df.drop(
    columns=[
        "Machine failure",
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ]
)

# Target variable
y = df["Machine failure"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Failure Distribution:")
print(y_train.value_counts())

# Train Random Forest Model

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)
# Convert categorical Type column into numeric columns

X_train = pd.get_dummies(X_train, columns=["Type"], drop_first=True)
X_test = pd.get_dummies(X_test, columns=["Type"], drop_first=True)

# Ensure training and testing columns match
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)

# Evaluate Model
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature Importance Analysis

import pandas as pd
import matplotlib.pyplot as plt

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

# Plot
plt.figure(figsize=(10, 6))
plt.barh(importance["Feature"], importance["Importance"])
plt.xlabel("Importance Score")
plt.title("Random Forest - Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

import re

X_train.columns = [
    re.sub(r'[\[\]<>]', '_', str(col))
    for col in X_train.columns
]

X_test.columns = [
    re.sub(r'[\[\]<>]', '_', str(col))
    for col in X_test.columns
]

# Model Comparison

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    )
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0)
    })

comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(comparison.round(3).to_string(index=False))
# XGBoost Detailed Evaluation

print("\nXGBOOST DETAILED EVALUATION:")

# Train XGBoost model
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(X_train, y_train)
joblib.dump(xgb_model, "models/xgboost_model.pkl")
print("XGBoost model saved successfully!")

# Predictions
xgb_predictions = xgb_model.predict(X_test)
xgb_probabilities = xgb_model.predict_proba(X_test)[:, 1]

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, xgb_predictions))

# ROC-AUC Score
roc_auc = roc_auc_score(y_test, xgb_probabilities)
print("ROC-AUC Score:", round(roc_auc, 3))

# Confusion Matrix
cm = confusion_matrix(y_test, xgb_predictions)

print("\nConfusion Matrix:")
print(cm)

# Visualizations
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    xgb_predictions,
    ax=axes[0],
    cmap="Blues"
)
axes[0].set_title("Confusion Matrix")

RocCurveDisplay.from_predictions(
    y_test,
    xgb_probabilities,
    ax=axes[1]
)
axes[1].set_title("ROC Curve")

PrecisionRecallDisplay.from_predictions(
    y_test,
    xgb_probabilities,
    ax=axes[2]
)
axes[2].set_title("Precision-Recall Curve")

plt.tight_layout()
plt.show()