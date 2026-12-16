# Breast Cancer Clinical Triage & Explainability (Data Mining Project)

This repository holds all the code, datasets, and output results for **Group 13's Data Mining & Knowledge Discovery project**

---

## 1. What Every File Does

### Python Pipeline Scripts (Run in This Exact Order)
1. **`01_explore_and_export.py`** — Loads the raw dataset (`data.csv`), performs initial data auditing, and exports the cleaned dataset (`breast_cancer_clean.csv`) and WEKA format (`breast_cancer.arff`).
2. **`02_preprocess_and_select.py`** — Cleans/scales the 30 tumor features and selects the most relevant biomarkers, saving the chosen subset to `selected_features.json`.
3. **`03_train_and_evaluate.py`** — Trains and evaluates our machine learning models using 10-Fold Stratified Cross-Validation and holdout testing, exporting `cv_benchmark_results.csv`, `cv_oof_predictions.csv`, `test_benchmark_results.csv`, `test_predictions.csv`, and `fig1_model_comparison.png`.
4. **`04_optimize_and_explain.py`** — Runs SHAP biomarker explainability and our PuLP MILP 3-tier clinical triage optimization, generating `triage_policy_comparison.csv`, `fig2_triage_pareto.png`, and `fig3_shap_summary.png`.

### Datasets & Results
* **`data.csv`** — Original raw Wisconsin Breast Cancer dataset.
* **`breast_cancer_clean.csv` & `breast_cancer.arff`** — Cleaned datasets ready for Python and WEKA.
* **`selected_features.json`** — List of selected biomarker features from Module 2.
* **`*.csv` result files** — Saved metrics and predictions used directly in our IEEE report tables.
* **`fig1_*.png`, `fig2_*.png`, `fig3_*.png`** — High-resolution figures ready to embed in our IEEE LaTeX report.

---

## 2. How to Download & Run the Code (First-Time Setup)

### Step 1: Download the Repository
1. Click the green **`<> Code`** button at the top of this GitHub page.
2. Either copy the HTTPS URL and run `git clone <URL>` in your VS Code terminal, **or** click **Download ZIP**, extract the folder, and open it in **VS Code** (`File > Open Folder...`).

### Step 2: Create a Virtual Environment (`.venv`)
Open a terminal inside VS Code (`Terminal > New Terminal`) and run the commands for your operating system:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install pandas numpy scikit-learn shap pulp matplotlib seaborn
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn shap pulp matplotlib seaborn
```
*(You will know it worked when `(.venv)` appears at the start of your terminal line.)*

### Step 3: Run the Scripts
Run the scripts one by one in order:
```bash
python 01_explore_and_export.py
python 02_preprocess_and_select.py
python 03_train_and_evaluate.py
python 04_optimize_and_explain.py
```

---

## 3. Beginner's GitHub Cheat Sheet (So Nobody Loses Work)

Whenever you make edits to a script or add report notes and want to sync with the team, always follow these **3 commands in order**:

1. **Pull latest changes first** (always do this before editing so you don't overwrite someone else's work):
   ```bash
   git pull origin main
   ```
2. **Save your changes locally**:
   ```bash
   git add .
   git commit -m "Short note about what you changed"
   ```
3. **Upload to GitHub**:
   ```bash
   git push origin main
   ```

> **Important:** Never upload your `.venv` folder to GitHub—our `.gitignore` file already blocks it automatically, so just leave `.gitignore` as it is!

---

## 4. What We Still Need to Finish (Before End of January 2027)
All coding and experiments are complete! Remaining tasks for the group:
- [ ] **IEEE Conference Report (LaTeX, max 10 pages):** Write up the introduction, methodology (Modules 1–4), WEKA vs. Python comparison, SHAP explainability, and triage optimization discussion.
- [ ] **Data Dictionary Appendix:** Document all 30 tumor features in a clean reference table (does not count toward the 10-page limit).
- [ ] **Final Submission Archive:** Package the final 10-page PDF report, Data Dictionary appendix, Python scripts, and WEKA files.
