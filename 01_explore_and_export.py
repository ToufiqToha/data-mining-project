import arff
import pandas as pd

# 1. Load raw Kaggle dataset
df_raw = pd.read_csv("data.csv")

print("Raw shape (rows, columns):", df_raw.shape)
print("\nColumns with missing values:")
missing = df_raw.isna().sum()
print(missing[missing > 0])

# 2. Clean non-feature ID and trailing empty column
cols_to_drop = [col for col in ["id", "Unnamed: 32"] if col in df_raw.columns]
df = df_raw.drop(columns=cols_to_drop).copy()

# Map 'M' / 'B' to clear clinical labels
df["diagnosis"] = df["diagnosis"].map({"M": "Malignant", "B": "Benign"})

print("\nCleaned shape (rows, columns):", df.shape)
print("\nClass distribution:")
print(df["diagnosis"].value_counts())

print("\nScale comparison across 4 sample features:")
sample_cols = ["radius_mean", "area_mean", "area_worst", "smoothness_mean"]
print(df[sample_cols].describe().loc[["min", "mean", "max"]].round(4))

# 3. Export cleaned CSV and WEKA ARFF file
df.to_csv("breast_cancer_clean.csv", index=False)

feature_cols = [col for col in df.columns if col != "diagnosis"]
arff_payload = {
    "description": "Breast Cancer Wisconsin (Diagnostic) - Cleaned Kaggle Dataset",
    "relation": "breast_cancer_diagnostic",
    "attributes": [(col, "REAL") for col in feature_cols]
    + [("diagnosis", ["Malignant", "Benign"])],
    "data": df[feature_cols + ["diagnosis"]].values.tolist(),
}

with open("breast_cancer.arff", "w", encoding="utf-8") as f:
    arff.dump(arff_payload, f)

print("\nSaved breast_cancer_clean.csv and breast_cancer.arff successfully!")