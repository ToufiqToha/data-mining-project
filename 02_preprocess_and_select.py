import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load cleaned dataset and encode Malignant = 1 (positive clinical class)
df = pd.read_csv("breast_cancer_clean.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({"Malignant": 1, "Benign": 0})

# 2. Stratified 80/20 Train-Test Split (before scaling to prevent data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test), columns=X.columns, index=X_test.index
)

print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
print(f"Malignant ratio -> Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}\n")

# 3. Check Multicollinearity (pairs with |r| > 0.90 on training set)
corr_matrix = X_train.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr_pairs = [
    (col, row, round(upper.loc[row, col], 3))
    for col in upper.columns
    for row in upper.index
    if pd.notna(upper.loc[row, col]) and upper.loc[row, col] > 0.90
]
print(f"Highly correlated feature pairs (|r| > 0.90): {len(high_corr_pairs)}")
for f1, f2, r in sorted(high_corr_pairs, key=lambda x: -x[2])[:8]:
    print(f"  - {f1} <-> {f2}: r = {r}")

# 4. Method A (Filter): ANOVA F-score & Mutual Information
f_scores, _ = f_classif(X_train_scaled, y_train)
mi_scores = mutual_info_classif(X_train_scaled, y_train, random_state=42)

# 5. Method B (Wrapper): Recursive Feature Elimination with 5-Fold Stratified CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rfecv = RFECV(
    estimator=LogisticRegression(max_iter=1000, random_state=42),
    step=1,
    cv=cv,
    scoring="roc_auc",
)
rfecv.fit(X_train_scaled, y_train)
print(f"\nRFECV optimal number of features (5-fold ROC-AUC): {rfecv.n_features_}")

# 6. Method C (Embedded): Random Forest Gini Importance
rf = RandomForestClassifier(n_estimators=300, random_state=42)
rf.fit(X_train, y_train)

# 7. Combine rankings across all methods
summary = pd.DataFrame(
    {
        "feature": X.columns,
        "anova_f": f_scores,
        "mutual_info": mi_scores,
        "rf_importance": rf.feature_importances_,
        "rfecv_selected": rfecv.support_,
    }
)
summary["avg_rank"] = (
    summary["anova_f"].rank(ascending=False)
    + summary["mutual_info"].rank(ascending=False)
    + summary["rf_importance"].rank(ascending=False)
) / 3.0
summary = summary.sort_values("avg_rank").reset_index(drop=True)

print("\nTop 12 Consensus Features Across Filter, Wrapper & Embedded Methods:")
print(summary.head(12).to_string(index=False))

# Save top 10 consensus features for Module 3 modeling
top_10_features = summary.head(10)["feature"].tolist()
with open("selected_features.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "top_10_consensus": top_10_features,
            "rfecv_optimal": X.columns[rfecv.support_].tolist(),
        },
        f,
        indent=2,
    )

print("\nSaved selected_features.json successfully!")