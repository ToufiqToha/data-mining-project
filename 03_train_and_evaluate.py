import json
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load cleaned data and reproduce the exact 80/20 stratified split
df = pd.read_csv("breast_cancer_clean.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({"Malignant": 1, "Benign": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

with open("selected_features.json", "r", encoding="utf-8") as f:
    selected_data = json.load(f)

top_10_features = selected_data["top_10_consensus"]

# 2. Build a Decorrelated Feature Subset (|r| <= 0.90) strictly on X_train
f_scores, _ = f_classif(X_train, y_train)
mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
rf_ranker = RandomForestClassifier(n_estimators=300, random_state=42).fit(X_train, y_train)

rank_df = pd.DataFrame(
    {
        "feature": X.columns,
        "avg_rank": (
            pd.Series(f_scores).rank(ascending=False)
            + pd.Series(mi_scores).rank(ascending=False)
            + pd.Series(rf_ranker.feature_importances_).rank(ascending=False)
        )
        / 3.0,
    }
).sort_values("avg_rank")

corr_train = X_train.corr().abs()
decorrelated_features = []
for feat in rank_df["feature"]:
    if all(corr_train.loc[feat, kept] <= 0.90 for kept in decorrelated_features):
        decorrelated_features.append(feat)

print(f"Feature Subsets -> All: {X.shape[1]} | Top-10 Consensus: {len(top_10_features)} | Decorrelated (|r|<=0.90): {len(decorrelated_features)}")
print("Decorrelated features:", decorrelated_features)

# 3. Define 5 model families wrapped in leak-free preprocessing pipelines
def get_models():
    return {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))]
        ),
        "SVM (RBF)": Pipeline(
            [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42))]
        ),
        "Random Forest": Pipeline(
            [("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=300, random_state=42))]
        ),
        "Gradient Boosting": Pipeline(
            [("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42))]
        ),
        "MLP Neural Net": Pipeline(
            [("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42))]
        ),
    }

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "brier": "neg_brier_score",
}

# 4. Ablation Study across Feature Subsets (10-Fold Stratified CV on X_train)
feature_sets = {
    "All_30": list(X.columns),
    "Top10_Consensus": top_10_features,
    "Decorrelated": decorrelated_features,
}

cv_rows = []
for set_name, cols in feature_sets.items():
    for model_name, pipe in get_models().items():
        scores = cross_validate(pipe, X_train[cols], y_train, cv=cv, scoring=scoring)
        cv_rows.append(
            {
                "Feature_Set": set_name,
                "Model": model_name,
                "CV_ROC_AUC": scores["test_roc_auc"].mean(),
                "CV_PR_AUC": scores["test_pr_auc"].mean(),
                "CV_Recall": scores["test_recall"].mean(),
                "CV_Precision": scores["test_precision"].mean(),
                "CV_F1": scores["test_f1"].mean(),
                "CV_Brier": -scores["test_brier"].mean(),
            }
        )

cv_results = pd.DataFrame(cv_rows).sort_values(["CV_ROC_AUC", "CV_F1"], ascending=False)
print("\n=== 10-Fold Stratified CV Results (Sorted by ROC-AUC) ===")
print(cv_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
cv_results.to_csv("cv_benchmark_results.csv", index=False)

# 5. Evaluate All 5 Models on Held-Out Test Set (All_30 vs Decorrelated) & Save Probabilities
oof_df = pd.DataFrame({"y_true": y_train.values}, index=X_train.index)
test_pred_df = pd.DataFrame({"y_true": y_test.values}, index=X_test.index)
test_rows = []

for set_name in ["All_30", "Decorrelated"]:
    cols = feature_sets[set_name]
    for model_name, pipe in get_models().items():
        tag = f"{model_name}_{set_name}".replace(" ", "_").replace("(", "").replace(")", "")
        
        # Out-of-fold training probabilities (for leak-free threshold/PuLP tuning in Module 4)
        oof_probs = cross_val_predict(pipe, X_train[cols], y_train, cv=cv, method="predict_proba")[:, 1]
        oof_df[tag] = oof_probs

        # Fit on full X_train, evaluate once on unseen X_test
        pipe.fit(X_train[cols], y_train)
        test_probs = pipe.predict_proba(X_test[cols])[:, 1]
        test_preds = (test_probs >= 0.50).astype(int)
        test_pred_df[tag] = test_probs

        tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
        test_rows.append(
            {
                "Feature_Set": set_name,
                "Model": model_name,
                "Test_ROC_AUC": roc_auc_score(y_test, test_probs),
                "Test_PR_AUC": average_precision_score(y_test, test_probs),
                "Recall": recall_score(y_test, test_preds),
                "Precision": precision_score(y_test, test_preds),
                "F1": f1_score(y_test, test_preds),
                "Brier": brier_score_loss(y_test, test_probs),
                "TP": tp,
                "FN": fn,
                "FP": fp,
                "TN": tn,
            }
        )

test_results = pd.DataFrame(test_rows).sort_values(["Test_ROC_AUC", "Recall"], ascending=False)
print("\n=== Held-Out Test Set Performance (n=114: 42 Malignant, 72 Benign) ===")
print(test_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

oof_df.to_csv("cv_oof_predictions.csv")
test_pred_df.to_csv("test_predictions.csv")
test_results.to_csv("test_benchmark_results.csv", index=False)
print("\nSaved cv_benchmark_results.csv, test_benchmark_results.csv, cv_oof_predictions.csv, and test_predictions.csv!")