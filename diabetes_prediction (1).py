# ============================================================
#   Diabetes Prediction System
#   Dataset : Pima Indians Diabetes Dataset (Kaggle)
#   Model   : Random Forest Classifier
#   Author  : Nail Ramzan Bhatti
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings("ignore")

# ── 1. LOAD DATASET ──────────────────────────────────────────
# Download from: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
# Save as 'diabetes.csv' in the same folder as this script.

df = pd.read_csv("diabetes.csv")

print("=" * 55)
print("       DIABETES PREDICTION SYSTEM")
print("=" * 55)

print("\n[1] Dataset Overview")
print(f"    Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")
print(f"    Diabetic patients   : {df['Outcome'].sum()}")
print(f"    Non-diabetic patients: {(df['Outcome'] == 0).sum()}")

# ── 2. DATA PREPROCESSING ────────────────────────────────────
print("\n[2] Data Preprocessing")

# Replace biologically impossible 0s with NaN
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[zero_cols] = df[zero_cols].replace(0, np.nan)

# Fill missing values with median (robust to outliers)
for col in zero_cols:
    median = df[col].median()
    df[col].fillna(median, inplace=True)
    print(f"    Filled missing '{col}' values with median ({median:.1f})")

# ── 3. EXPLORATORY DATA ANALYSIS ─────────────────────────────
print("\n[3] Exploratory Data Analysis — saving plots...")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Feature Distributions by Outcome", fontsize=14, fontweight='bold')
features = ['Glucose', 'BMI', 'Age', 'BloodPressure',
            'Insulin', 'SkinThickness', 'DiabetesPedigreeFunction', 'Pregnancies']

for ax, feat in zip(axes.flatten(), features):
    df[df['Outcome'] == 0][feat].hist(ax=ax, alpha=0.6, label='No Diabetes', color='steelblue', bins=20)
    df[df['Outcome'] == 1][feat].hist(ax=ax, alpha=0.6, label='Diabetes',    color='tomato',    bins=20)
    ax.set_title(feat, fontsize=11)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150)
plt.close()
print("    Saved: eda_distributions.png")

# Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()
print("    Saved: correlation_heatmap.png")

# ── 4. FEATURE ENGINEERING & SPLIT ───────────────────────────
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[4] Train / Test Split")
print(f"    Training samples : {X_train.shape[0]}")
print(f"    Testing  samples : {X_test.shape[0]}")

# ── 5. TRAIN MODELS ──────────────────────────────────────────
print("\n[5] Training Models...")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

# Logistic Regression (for comparison)
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
lr_pred = lr.predict(X_test_sc)
lr_prob = lr.predict_proba(X_test_sc)[:, 1]

# ── 6. EVALUATION ────────────────────────────────────────────
print("\n[6] Model Evaluation")
print("-" * 40)

for name, pred, prob in [
    ("Random Forest",       rf_pred, rf_prob),
    ("Logistic Regression", lr_pred, lr_prob),
]:
    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)
    print(f"\n  {name}")
    print(f"    Accuracy : {acc * 100:.2f}%")
    print(f"    ROC-AUC  : {auc:.4f}")
    print(f"    Classification Report:\n")
    print(classification_report(y_test, pred,
          target_names=["No Diabetes", "Diabetes"], indent=4))

# ── 7. CONFUSION MATRIX ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, pred) in zip(axes, [
    ("Random Forest",       rf_pred),
    ("Logistic Regression", lr_pred),
]):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=["No Diabetes", "Diabetes"],
                yticklabels=["No Diabetes", "Diabetes"])
    ax.set_title(f"Confusion Matrix — {name}", fontweight='bold')
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()
print("\n    Saved: confusion_matrices.png")

# ── 8. ROC CURVE ─────────────────────────────────────────────
plt.figure(figsize=(8, 6))
for name, prob in [("Random Forest", rf_prob), ("Logistic Regression", lr_prob)]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label="Random Classifier")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curve Comparison", fontsize=13, fontweight='bold')
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()
print("    Saved: roc_curve.png")

# ── 9. FEATURE IMPORTANCE ────────────────────────────────────
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='steelblue', edgecolor='white')
plt.title("Feature Importance — Random Forest", fontsize=13, fontweight='bold')
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("    Saved: feature_importance.png")

# ── 10. PREDICT A NEW PATIENT ────────────────────────────────
print("\n[7] Sample Prediction (New Patient)")
print("-" * 40)

# [Pregnancies, Glucose, BloodPressure, SkinThickness,
#  Insulin, BMI, DiabetesPedigreeFunction, Age]
new_patient = np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])
new_patient[0][4] = df['Insulin'].median()  # fill 0 insulin with median

prediction = rf.predict(new_patient)
probability = rf.predict_proba(new_patient)[0][1]

print(f"    Input  : Glucose=148, BMI=33.6, Age=50")
print(f"    Result : {'⚠ DIABETIC' if prediction[0] == 1 else '✓ NOT DIABETIC'}")
print(f"    Diabetes Probability: {probability * 100:.1f}%")

print("\n" + "=" * 55)
print("  All plots saved. Project complete!")
print("=" * 55)
