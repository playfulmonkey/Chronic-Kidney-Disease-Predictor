# notebooks/eda.py
# Purpose: Load and explore the CKD dataset before building the ML pipeline

import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
ckd = fetch_ucirepo(id=336)

X = ckd.data.features
y = ckd.data.targets

df = pd.concat([X, y], axis=1)
df.rename(columns={'class': 'target'}, inplace=True)

print("=" * 50)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 50)

# ─────────────────────────────────────────
# 2. BASIC SHAPE AND STRUCTURE
# ─────────────────────────────────────────
print(f"\nShape: {df.shape}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# ─────────────────────────────────────────
# 3. FIRST LOOK AT THE DATA
# ─────────────────────────────────────────
print("\nFirst 5 Rows:")
print(df.head())

print("\nBasic Statistics:")
print(df.describe())

# ─────────────────────────────────────────
# 4. TARGET DISTRIBUTION
# ─────────────────────────────────────────
print("\nTarget Distribution:")
print(df['target'].value_counts())
print(f"\nClass Balance:")
print(df['target'].value_counts(normalize=True) * 100)

# ─────────────────────────────────────────
# 5. MISSING VALUES
# ─────────────────────────────────────────
print("\nMissing Values Per Column:")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct.round(2)
})
print(missing_df[missing_df['Missing Count'] > 0])

# ─────────────────────────────────────────
# 6. CATEGORICAL vs NUMERICAL COLUMNS
# ─────────────────────────────────────────
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=['number']).columns.tolist()

print(f"\nCategorical Columns ({len(categorical_cols)}):")
print(categorical_cols)

print(f"\nNumerical Columns ({len(numerical_cols)}):")
print(numerical_cols)

# ─────────────────────────────────────────
# 7. SAVE DATASET LOCALLY
# ─────────────────────────────────────────
df.to_csv('../dataset/ckd_raw.csv', index=False)
print("\n✅ Raw dataset saved to dataset/ckd_raw.csv")