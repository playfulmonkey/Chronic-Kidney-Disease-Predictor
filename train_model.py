# train_model.py
# Purpose: Complete ML pipeline — preprocessing, training, evaluation, saving best model

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve, ConfusionMatrixDisplay)
from sklearn.impute import SimpleImputer

# ─────────────────────────────────────────
# 1. LOAD RAW DATASET
# ─────────────────────────────────────────
print("=" * 55)
print(" STEP 1: Loading Dataset")
print("=" * 55)

df = pd.read_csv('dataset/ckd_raw.csv')
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ─────────────────────────────────────────
# 2. CLEAN TARGET COLUMN
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 2: Cleaning Target Column")
print("=" * 55)

# Fix messy values like 'ckd\t' we spotted in EDA
df['target'] = df['target'].str.strip()
df['target'] = df['target'].replace({'ckd': 1, 'notckd': 0})
df = df[df['target'].isin([0, 1])]  # Drop any remaining bad rows
df['target'] = df['target'].astype(int)

print(f"Target distribution after cleaning:")
print(df['target'].value_counts())

# ─────────────────────────────────────────
# 3. SEPARATE FEATURES AND TARGET
# ─────────────────────────────────────────
X = df.drop('target', axis=1)
y = df['target']

# Identify column types
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

print(f"\nNumerical columns: {len(numerical_cols)}")
print(f"Categorical columns: {len(categorical_cols)}")

# ─────────────────────────────────────────
# 4. HANDLE MISSING VALUES
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 3: Handling Missing Values")
print("=" * 55)

# Fill numerical columns with median
# Median is preferred over mean in medical data because
# outliers (e.g. extreme blood pressure) won't skew it
num_imputer = SimpleImputer(strategy='median')
X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])

# Fill categorical columns with most frequent value (mode)
cat_imputer = SimpleImputer(strategy='most_frequent')
X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

print("✅ Missing values handled")
print(f"Remaining missing values: {X.isnull().sum().sum()}")

# ─────────────────────────────────────────
# 5. ENCODE CATEGORICAL VARIABLES
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 4: Encoding Categorical Variables")
print("=" * 55)

# LabelEncoder converts text categories to numbers
# e.g. 'yes' -> 1, 'no' -> 0
le = LabelEncoder()
for col in categorical_cols:
    X[col] = le.fit_transform(X[col].astype(str))

print("✅ Categorical columns encoded")
print(f"Sample encoded values:\n{X[categorical_cols].head(3)}")

# ─────────────────────────────────────────
# 6. SAVE CLEANED DATASET
# ─────────────────────────────────────────
cleaned_df = X.copy()
cleaned_df['target'] = y.values
cleaned_df.to_csv('dataset/ckd_cleaned.csv', index=False)
print("\n✅ Cleaned dataset saved to dataset/ckd_cleaned.csv")

# ─────────────────────────────────────────
# 7. TRAIN TEST SPLIT
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 5: Train-Test Split")
print("=" * 55)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 80% training, 20% testing
    random_state=42,     # Ensures reproducibility
    stratify=y           # Maintains class balance in both splits
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")

print("\n✅ Preprocessing complete! Ready for model training.")
# ─────────────────────────────────────────
# 8. DEFINE MODELS
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 6: Training & Evaluating All Models")
print("=" * 55)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(probability=True, random_state=42)
}

# ─────────────────────────────────────────
# 9. TRAIN, PREDICT & EVALUATE EACH MODEL
# ─────────────────────────────────────────
results = []  # Store results for comparison table

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluate
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)

    results.append({
        'Model':     name,
        'Accuracy':  round(acc,  4),
        'Precision': round(prec, 4),
        'Recall':    round(rec,  4),
        'F1 Score':  round(f1,   4),
        'ROC-AUC':   round(auc,  4)
    })

    print(f"\n✅ {name}")
    print(f"   Accuracy : {acc:.4f}")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall   : {rec:.4f}")
    print(f"   F1 Score : {f1:.4f}")
    print(f"   ROC-AUC  : {auc:.4f}")

# ─────────────────────────────────────────
# 10. MODEL COMPARISON TABLE
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 7: Model Comparison Table")
print("=" * 55)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('ROC-AUC', ascending=False).reset_index(drop=True)
print(results_df.to_string(index=False))

# Save comparison table
results_df.to_csv('dataset/model_comparison.csv', index=False)
print("\n✅ Model comparison saved to dataset/model_comparison.csv")

# ─────────────────────────────────────────
# CROSS VALIDATION CHECK
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" CROSS VALIDATION CHECK (5-Fold)")
print("=" * 55)

from sklearn.model_selection import cross_val_score

for name, model in models.items():
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
    print(f"{name}")
    print(f"   CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
# ─────────────────────────────────────────
# 11. SELECT BEST MODEL AUTOMATICALLY
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 8: Selecting Best Model")
print("=" * 55)

best_row   = results_df.iloc[0]
best_name  = best_row['Model']
best_model = models[best_name]

print(f"🏆 Best Model: {best_name}")
print(f"   ROC-AUC  : {best_row['ROC-AUC']}")
print(f"   Accuracy : {best_row['Accuracy']}")
print(f"   Recall   : {best_row['Recall']}")

# ─────────────────────────────────────────
# 12. SAVE BEST MODEL WITH PICKLE
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 9: Saving Best Model")
print("=" * 55)

with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"✅ Best model saved as model.pkl")
print(f"\n🎉 Training pipeline complete!")

# ─────────────────────────────────────────
# 13. VISUALIZATIONS
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" STEP 10: Generating Visualizations")
print("=" * 55)

os.makedirs('images', exist_ok=True)

# ── A. CORRELATION HEATMAP ──────────────
plt.figure(figsize=(14, 10))
cleaned_df = pd.read_csv('dataset/ckd_cleaned.csv')
corr = cleaned_df.corr()
sns.heatmap(
    corr,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    linewidths=0.5,
    annot_kws={"size": 7}
)
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig('images/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Correlation heatmap saved")

# ── B. CONFUSION MATRIX ─────────────────
plt.figure(figsize=(8, 6))
rf_model = models['Random Forest']
y_pred_rf = rf_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Not CKD', 'CKD']
)
disp.plot(cmap='Blues', colorbar=False)
plt.title('Confusion Matrix — Random Forest', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('images/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Confusion matrix saved")

# ── C. ROC CURVE (ALL MODELS) ───────────
plt.figure(figsize=(10, 7))

colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']

for (name, model), color in zip(models.items(), colors):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {auc:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve — All Models', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/roc_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ ROC curve saved")

# ── D. FEATURE IMPORTANCE ───────────────
plt.figure(figsize=(10, 8))
rf = models['Random Forest']
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True)

colors_bar = ['#e74c3c' if i >= len(importances) - 5
              else '#3498db' for i in range(len(importances))]

importances.plot(
    kind='barh',
    color=colors_bar,
    edgecolor='white',
    linewidth=0.5
)
plt.title('Feature Importance — Random Forest', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.axvline(x=0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig('images/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Feature importance saved")

print("\n🎉 All visualizations saved to images/ folder!")