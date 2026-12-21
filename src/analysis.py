
# ============================================================
# Lesson 8 Individual Assignment
# Predictive Modeling Using Scikit-Learn
# PulseCare Health Systems
# Student: Binu Gayak
# ============================================================

# 1. Import Libraries

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    r2_score,
    mean_squared_error
)


# 2. Load Dataset

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "Synthetic_patient-HealthCare-Monitoring_dataset (1).csv"
)

print("=" * 60)
print("PULSECARE HEALTH SYSTEMS - PREDICTIVE MODELING")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}\n"
        "Please check the CSV filename and data folder."
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())


# 3. Classification Model
# Objective: Predict whether the Heart Rate Alert is abnormal.

print("\n" + "=" * 60)
print("CLASSIFICATION MODEL - LOGISTIC REGRESSION")
print("=" * 60)

# Convert alert labels into numerical values.
# ABNORMAL = 1 and NORMAL = 0

df["Target_Alert"] = df["Heart Rate Alert"].map({
    "ABNORMAL": 1,
    "NORMAL": 0
})

# Check whether any alert values were not mapped.
if df["Target_Alert"].isnull().any():
    raise ValueError(
        "Some Heart Rate Alert values were not mapped. "
        "Check the unique values in the column."
    )

# Select input features and target variable.

X = df[
    [
        "SpO2 Level (%)",
        "Body Temperature (°C)",
        "Systolic Blood Pressure (mmHg)",
        "Diastolic Blood Pressure (mmHg)"
    ]
]

y = df["Target_Alert"]

print("\nFeature Matrix Shape:", X.shape)
print("Target Vector Shape:", y.shape)

print("\nTarget Distribution:")
print(y.value_counts())


# 4. Split Classification Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nClassification Training Data:", X_train.shape)
print("Classification Testing Data:", X_test.shape)


# 5. Feature Scaling

scaler = StandardScaler()

# Fit scaler only on training data.
X_train_scaled = scaler.fit_transform(X_train)

# Use the same scaler to transform testing data.
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed successfully!")


# 6. Train Logistic Regression Model

classification_model = LogisticRegression()

classification_model.fit(
    X_train_scaled,
    y_train
)

print("\nLogistic Regression model trained successfully!")


# 7. Classification Prediction and Evaluation

y_pred_class = classification_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred_class)

cm = confusion_matrix(y_test, y_pred_class)

print("\nClassification Accuracy:", round(accuracy, 4))

print("\nConfusion Matrix:")
print(cm)


# 8. Classification Confusion Matrix Visualization

plt.figure(figsize=(6, 4))

plt.imshow(cm, interpolation="nearest", cmap="Blues")

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Normal", "Abnormal"])
plt.yticks([0, 1], ["Normal", "Abnormal"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="black"
        )

plt.colorbar()
plt.tight_layout()
plt.show()


# 9. Regression Model
# Objective: Predict Systolic Blood Pressure.

print("\n" + "=" * 60)
print("REGRESSION MODEL - LINEAR REGRESSION")
print("=" * 60)

# Select regression input features.

X_reg = df[
    [
        "Heart Rate (bpm)",
        "Diastolic Blood Pressure (mmHg)",
        "Body Temperature (°C)"
    ]
]

# Target variable.

y_reg = df["Systolic Blood Pressure (mmHg)"]

print("\nRegression Feature Matrix Shape:", X_reg.shape)
print("Regression Target Shape:", y_reg.shape)


# 10. Split Regression Dataset

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

print("\nRegression Training Data:", X_reg_train.shape)
print("Regression Testing Data:", X_reg_test.shape)


# 11. Train Linear Regression Model

regression_model = LinearRegression()

regression_model.fit(
    X_reg_train,
    y_reg_train
)

print("\nLinear Regression model trained successfully!")


# 12. Regression Prediction and Evaluation

y_pred_reg = regression_model.predict(X_reg_test)

r2 = r2_score(y_reg_test, y_pred_reg)

mse = mean_squared_error(y_reg_test, y_pred_reg)

print("\nRegression R2 Score:", round(r2, 4))
print("Regression Mean Squared Error:", round(mse, 4))


# 13. Compare Actual and Predicted Values

results = pd.DataFrame({
    "Actual Systolic BP": y_reg_test.values,
    "Predicted Systolic BP": y_pred_reg
})

print("\nFirst 10 Actual vs Predicted Values:")
print(results.head(10).round(2))


# 14. Regression Visualization

plt.figure(figsize=(7, 5))

plt.scatter(
    y_reg_test,
    y_pred_reg,
    alpha=0.5
)

plt.xlabel("Actual Systolic Blood Pressure")
plt.ylabel("Predicted Systolic Blood Pressure")

plt.title("Actual vs Predicted Systolic Blood Pressure")

plt.tight_layout()
plt.show()


# 15. Final Summary

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION SUMMARY")
print("=" * 60)

print(f"Classification Accuracy: {accuracy:.4f}")
print(f"Regression R2 Score: {r2:.4f}")
print(f"Regression Mean Squared Error: {mse:.4f}")

print("\nBoth predictive modeling tasks completed successfully!")

print("=" * 60)
