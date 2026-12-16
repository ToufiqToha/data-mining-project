import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load dataset, split, and saved OOF / Test predictions
df = pd.read_csv("breast_cancer_clean.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({"Malignant": 1, "Benign": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

oof_df = pd.read_csv("cv_oof_predictions.csv", index_col=0)
test_pred_df = pd.read_csv("test_predictions.csv", index_col=0)
test_bench = pd.read_csv("test_benchmark_results.csv")

model_col = "Logistic_Regression_Decorrelated"
p_oof = oof_df[model_col].values
y_oof = oof_df["y_true"].values
p_test = test_pred_df[model_col].values
y_true = test_pred_df["y_true"].values

# Clinical cost parameters (relative cost units)
C_FN = 20.0   # Cost of discharging a Malignant case (False Negative)
C_FP = 1.0    # Cost of unnecessary immediate oncology fast-track (False Positive)
C_REV = 0.35  # Cost of senior pathologist secondary review (resolves borderline cases)

# 2. Tune Cost-Optimal Single Threshold strictly on OOF Training Predictions
thresholds = np.linspace(0.05, 0.95, 181)
best_thresh = 0.50
best_oof_cost = float("inf")

for t in thresholds:
    preds = (p_oof >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_oof, preds).ravel()
    cost = C_FN * fn + C_FP * fp
    if cost < best_oof_cost:
        best_oof_cost = cost
        best_thresh = float(t)

print(f"OOF Cost-Optimal Single Threshold (C_FN={C_FN}, C_FP={C_FP}): t* = {best_thresh:.3f}")

# 3. Mixed-Integer Linear Programming (3-Tier Clinical Triage Optimizer via HiGHS MILP)
def solve_triage_milp(probs, review_budget_frac=0.10, c_fn=20.0, c_fp=1.0, c_rev=0.35):
    n = len(probs)
    max_reviews = int(np.floor(review_budget_frac * n))

    # Decision variables per patient i: [x_fast, x_rev, x_clear] in {0, 1}
    c = np.zeros(3 * n)
    c[0::3] = (1.0 - probs) * c_fp  # Expected cost of Fast-Track
    c[1::3] = c_rev                 # Operational cost of Specialist Review
    c[2::3] = probs * c_fn          # Expected cost of Routine Clear

    # Constraint matrix A:
    # Rows 0..n-1: x_fast + x_rev + x_clear == 1 (one action per patient)
    # Row n: sum(x_rev) <= max_reviews (specialist review capacity limit)
    A = np.zeros((n + 1, 3 * n))
    for i in range(n):
        A[i, 3 * i : 3 * i + 3] = 1.0
    A[n, 1::3] = 1.0

    lb = np.ones(n + 1)
    lb[n] = -np.inf
    ub = np.ones(n + 1)
    ub[n] = float(max_reviews)

    res = milp(
        c=c,
        integrality=np.ones(3 * n),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
    )
    z = np.round(res.x).astype(int)

    actions = []
    for i in range(n):
        if z[3 * i] == 1:
            actions.append("Fast-Track")
        elif z[3 * i + 1] == 1:
            actions.append("Specialist-Review")
        else:
            actions.append("Routine-Clear")
    return np.array(actions), max_reviews

# Evaluate 3 policies on Held-Out Test Set (n=114)
def evaluate_policy(name, actions, y_actual):
    fast_mask = actions == "Fast-Track"
    rev_mask = actions == "Specialist-Review"
    clear_mask = actions == "Routine-Clear"

    # Specialist review accurately resolves borderline cases; errors only occur on direct Clear/Fast-Track
    unreviewed_fn = int(np.sum((y_actual == 1) & clear_mask))
    unreviewed_fp = int(np.sum((y_actual == 0) & fast_mask))
    caught_malignant = int(np.sum((y_actual == 1) & (fast_mask | rev_mask)))
    total_malignant = int(np.sum(y_actual == 1))
    n_reviews = int(np.sum(rev_mask))
    realized_cost = C_FN * unreviewed_fn + C_FP * unreviewed_fp + C_REV * n_reviews

    return {
        "Policy": name,
        "Fast_Track": int(np.sum(fast_mask)),
        "Specialist_Review": n_reviews,
        "Routine_Clear": int(np.sum(clear_mask)),
        "Malignant_Caught": f"{caught_malignant}/{total_malignant}",
        "Missed_Cancer_FN": unreviewed_fn,
        "False_FastTrack_FP": unreviewed_fp,
        "Realized_Cost": round(realized_cost, 2),
    }

actions_default = np.where(p_test >= 0.50, "Fast-Track", "Routine-Clear")
actions_tuned = np.where(p_test >= best_thresh, "Fast-Track", "Routine-Clear")
actions_milp_10, cap_10 = solve_triage_milp(p_test, review_budget_frac=0.10, c_fn=C_FN, c_fp=C_FP, c_rev=C_REV)

policy_table = pd.DataFrame(
    [
        evaluate_policy("1. Default Binary (p >= 0.50)", actions_default, y_true),
        evaluate_policy(f"2. OOF Cost-Tuned Binary (p >= {best_thresh:.2f})", actions_tuned, y_true),
        evaluate_policy(f"3. MILP 3-Tier Triage (<=10% Review, n<={cap_10})", actions_milp_10, y_true),
    ]
)

print("\n=== Held-Out Test Set Prescriptive Triage Comparison (n=114) ===")
print(policy_table.to_string(index=False))
policy_table.to_csv("triage_policy_comparison.csv", index=False)

# 4. Capacity Sensitivity / Pareto Analysis (0% to 20% Specialist Review Budget)
budgets = [0.0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
pareto_rows = []
for b in budgets:
    act_b, max_b = solve_triage_milp(p_test, review_budget_frac=b, c_fn=C_FN, c_fp=C_FP, c_rev=C_REV)
    res_b = evaluate_policy(f"{int(b*100)}%", act_b, y_true)
    res_b["Budget_Pct"] = int(b * 100)
    pareto_rows.append(res_b)
pareto_df = pd.DataFrame(pareto_rows)

# 5. SHAP Explainability on Winning Decorrelated Logistic Regression Model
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

scaler = StandardScaler()
X_tr_dec = pd.DataFrame(scaler.fit_transform(X_train[decorrelated_features]), columns=decorrelated_features, index=X_train.index)
X_te_dec = pd.DataFrame(scaler.transform(X_test[decorrelated_features]), columns=decorrelated_features, index=X_test.index)

final_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_tr_dec, y_train)
explainer = shap.LinearExplainer(final_clf, X_tr_dec)
shap_values = explainer(X_te_dec)

mean_abs_shap = pd.DataFrame(
    {
        "feature": decorrelated_features,
        "mean_abs_shap": np.abs(shap_values.values).mean(axis=0),
        "coef": final_clf.coef_[0],
    }
).sort_values("mean_abs_shap", ascending=False)

print("\n=== Top 10 Global Biomarkers by Mean |SHAP| Impact ===")
print(mean_abs_shap.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Show borderline patients routed to Specialist Review by MILP
review_indices = np.where(actions_milp_10 == "Specialist-Review")[0]
print(f"\n=== Borderline Test Cases Routed to Specialist Review by MILP (n={len(review_indices)}) ===")
for idx in review_indices:
    actual_lbl = "Malignant" if y_true[idx] == 1 else "Benign"
    top_driver_i = int(np.argmax(np.abs(shap_values.values[idx])))
    driver_name = decorrelated_features[top_driver_i]
    driver_val = shap_values.values[idx, top_driver_i]
    print(
        f"  Test Patient #{idx:03d} | P(Malignant)={p_test[idx]:.3f} | True={actual_lbl:<9} "
        f"| Top SHAP driver: {driver_name} ({driver_val:+.2f})"
    )

# 6. Generate 3 High-Resolution Figures for Slides & IEEE Report
# Figure 1: Held-Out Test ROC-AUC Comparison
plt.figure(figsize=(8.5, 4.8))
plot_df = test_bench.copy()
plot_df["Label"] = plot_df["Model"] + " (" + plot_df["Feature_Set"] + ")"
plot_df = plot_df.sort_values("Test_ROC_AUC", ascending=True)
colors = ["#1f77b4" if "Decorrelated" in lbl else "#8c969e" for lbl in plot_df["Label"]]
plt.barh(plot_df["Label"], plot_df["Test_ROC_AUC"], color=colors)
plt.xlim(0.985, 1.000)
plt.xlabel("Held-Out Test ROC-AUC")
plt.title("Held-Out Test ROC-AUC: Decorrelated (21) vs. All Features (30)")
for i, v in enumerate(plot_df["Test_ROC_AUC"]):
    plt.text(v + 0.0002, i, f"{v:.4f}", va="center", fontsize=8.5)
plt.tight_layout()
plt.savefig("fig1_model_comparison.png", dpi=300)
plt.close()

# Figure 2: MILP Capacity vs. Clinical Cost & Missed Cancers
fig, ax1 = plt.subplots(figsize=(8.0, 4.6))
ax1.plot(pareto_df["Budget_Pct"], pareto_df["Realized_Cost"], marker="o", color="#1f77b4", linewidth=2, label="Total Realized Clinical Cost")
ax1.set_xlabel("Specialist Secondary Review Capacity (% of Cohort)")
ax1.set_ylabel("Total Realized Clinical Cost", color="#1f77b4")
ax1.tick_params(axis="y", labelcolor="#1f77b4")
ax1.grid(True, linestyle="--", alpha=0.4)

ax2 = ax1.twinx()
ax2.plot(pareto_df["Budget_Pct"], pareto_df["Missed_Cancer_FN"], marker="s", linestyle="--", color="#d62728", linewidth=2, label="Missed Cancers (FN)")
ax2.set_ylabel("Missed Malignant Cases (False Negatives)", color="#d62728")
ax2.tick_params(axis="y", labelcolor="#d62728")
ax2.set_ylim(-0.2, max(pareto_df["Missed_Cancer_FN"]) + 1)

plt.title("MILP Prescriptive Triage: Clinical Cost & Missed Cancers vs. Review Budget")
fig.tight_layout()
plt.savefig("fig2_triage_pareto.png", dpi=300)
plt.close()

# Figure 3: SHAP Beeswarm Summary Plot
plt.figure(figsize=(8.5, 5.5))
try:
    shap.plots.beeswarm(shap_values, max_display=12, show=False)
except Exception:
    shap.summary_plot(shap_values.values, X_te_dec, max_display=12, show=False)
plt.title("SHAP Feature Impact on Malignancy Risk (Decorrelated Logistic Regression)")
plt.tight_layout()
plt.savefig("fig3_shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nSaved triage_policy_comparison.csv, fig1_model_comparison.png, fig2_triage_pareto.png, and fig3_shap_summary.png!")