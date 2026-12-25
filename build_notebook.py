"""
Build and execute cardiovascular_disease_prediction.ipynb.

The notebook imports the reusable functions from
cardiovascular_prediction.py so the notebook and the script can never
disagree, while each step is still shown and explained cell by cell.
Executing it re-runs the full pipeline (a few minutes) and embeds the
real outputs.
"""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

PROJECT = Path(__file__).resolve().parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md("""
# Project 9: Cardiovascular Disease Prediction [Advanced]

**Objective:** Predict cardiovascular disease (`cardio`: 1 = disease present,
0 = absent) from age, gender, height, weight, blood pressure, cholesterol,
glucose and lifestyle habits, compare four classifiers, and build a
Low / Medium / High patient risk scoring system.

**Dataset:** [Kaggle Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
— 70,000 rows, 11 features, balanced target (about 50% each).

> ⚠️ Student ML project only — the risk score is **not** a medical diagnosis.
"""),
    md("""
## Step 1–2: Load the data and convert age

The CSV is semicolon-separated, so `sep=';'` is required. We drop `id`
(it carries no medical information) and convert age from days to years.
"""),
    code("""
import pandas as pd
from pathlib import Path
from IPython.display import Image, display

from cardiovascular_prediction import (
    FEATURES, TARGET, add_features, clean_data, eda_summary,
    feature_importances, load_data, plot_confusion, plot_eda,
    plot_importance, plot_risk_bands, plot_roc, risk_bands,
    train_and_evaluate,
)

raw = load_data(Path("data/cardio_train.csv"))
print(f"Rows: {len(raw):,}  Columns: {raw.shape[1]}")
print(f"Disease rate: {raw[TARGET].mean():.1%}")
raw.head()
"""),
    md("""
## Step 3: Clean impossible values

The raw data contains data-entry errors (systolic BP up to 16,020, height
55–250 cm, weight 10–200 kg). We remove, step by step:

- `ap_hi < ap_lo` (systolic below diastolic)
- negative/zero blood pressure
- `ap_hi > 250` or `< 70`; `ap_lo < 40` or `> 150`
- height outside 120–210 cm; weight outside 35–180 kg; BMI outside 12–70

Thresholds are generous — they remove errors, not unusual-but-possible patients.
"""),
    code("""
cleaned, cleaning = clean_data(raw)
cleaning
"""),
    md("""
## Step 4: Feature engineering

- **BMI** = weight / (height in metres)²
- **Blood-pressure category**: 0 Normal, 1 Elevated, 2 Stage 1,
  3 Stage 2, 4 Hypertensive crisis (AHA-style bands)
"""),
    code("""
cleaned = add_features(cleaned)
print(f"Cleaned rows: {len(cleaned):,}  Disease rate: {cleaned[TARGET].mean():.1%}")
cleaned[["age_years", "height", "weight", "bmi", "ap_hi", "ap_lo",
         "bp_category", TARGET]].describe().round(2)
"""),
    md("""
## Step 5: EDA — disease rate by risk factor

Age, cholesterol and BMI should show clear upward trends. Watch the smoking
result: smokers can appear *healthier* in raw rates because they are younger
on average in this dataset — association is not causation.
"""),
    code("""
eda = eda_summary(cleaned)
eda
"""),
    code("""
Path("charts").mkdir(exist_ok=True)
plot_eda(eda, Path("charts/eda_disease_rates.png"))
display(Image("charts/eda_disease_rates.png"))
"""),
    md("""
## Step 6: Stratified 80/20 split

Stratification keeps the ~50/50 class balance in both sets. Numeric scaling
(`StandardScaler`) and one-hot encoding happen inside each model's pipeline,
fitted on the training data only, so there is no data leakage.
"""),
    code("""
from sklearn.model_selection import train_test_split

X, y = cleaned[FEATURES], cleaned[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")
print(f"Train disease rate: {y_train.mean():.1%} | Test: {y_test.mean():.1%}")
"""),
    md("""
## Steps 7–8: Train, tune and evaluate four models

- **Decision Tree** and **Random Forest**: full training set.
- **SVM (RBF)** and **KNN**: random 15,000-row sample of the training set
  (they are slow on large data).
- Hyperparameters tuned with `RandomizedSearchCV` (3-fold CV, ROC-AUC).
- Evaluated on the same held-out test set with accuracy, ROC-AUC, recall,
  precision, F1 and confusion matrices. Training time (including tuning)
  is recorded for the comparison table.

*This cell takes a few minutes to run.*
"""),
    code("""
comparison, fitted, scores, matrices = train_and_evaluate(
    X_train, y_train, X_test, y_test)
comparison.drop(columns=["best_params"])
"""),
    code("""
print("Best hyperparameters:")
for _, row in comparison.iterrows():
    print(f"  {row['model']}: {row['best_params']}")
"""),
    md("""
Accuracy around **72–74%** is expected and normal for this dataset — the
features are simple clinical measurements with no ECG/imaging/detailed labs,
and some labels are noisy. In screening, **recall** matters most: missing a
sick patient is worse than a false alarm.
"""),
    code("""
plot_roc(y_test, scores, Path("charts/roc_curves.png"))
display(Image("charts/roc_curves.png"))

best_name = comparison.iloc[0]["model"]
plot_confusion(matrices[best_name], best_name,
               Path("charts/confusion_matrix_best.png"))
display(Image("charts/confusion_matrix_best.png"))
"""),
    md("""
## Step 9: Low / Medium / High risk bands

From the best model's predicted probabilities:
**Low** `p < 0.35`, **Medium** `0.35–0.65`, **High** `p > 0.65`.
Thresholds are symmetric around 0.50 and illustrative only — not clinical
cut-offs. A good scoring system shows the *observed* disease rate climbing
sharply from Low to High.
"""),
    code("""
best_model = fitted[best_name]
risk_model = best_model if hasattr(best_model, "predict_proba") \\
    else fitted["Random Forest"]
probabilities = risk_model.predict_proba(X_test)[:, 1]

bands = risk_bands(y_test, probabilities)
bands
"""),
    code("""
plot_risk_bands(bands, Path("charts/risk_bands.png"))
display(Image("charts/risk_bands.png"))
"""),
    md("""
## Top risk factors

Random Forest feature importances, with one-hot columns grouped back to
their original feature. Expect blood pressure, age, weight/BMI and
cholesterol at the top; coarse self-reported lifestyle flags contribute little.
"""),
    code("""
importance = feature_importances(fitted["Random Forest"])
importance
"""),
    code("""
plot_importance(importance, Path("charts/feature_importance.png"))
display(Image("charts/feature_importance.png"))
"""),
    md("""
## Conclusion and limitations

- After cleaning and feature engineering, the best model reaches roughly
  72–74% accuracy with a ROC-AUC around 0.80 — the expected range for this
  real-world dataset, and a good discussion point about label noise and
  limited features.
- The Low/Medium/High bands separate observed disease rates clearly, so the
  model is useful for **ranking** patients by risk.
- SVM/KNN were trained on an 15,000-row sample, so their scores are not
  directly comparable to full-data training.
- **Limitations:** single historical dataset, unknown label confirmation,
  3-level cholesterol/glucose, self-reported lifestyle flags, illustrative
  risk thresholds, no external validation.
- **Not medical advice:** this score is not a diagnosis and must never
  replace a clinician's judgement.
"""),
]


def main() -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    print("Executing notebook (re-runs the full pipeline)...")
    executor = ExecutePreprocessor(timeout=900, kernel_name="python3")
    executor.preprocess(nb, {"metadata": {"path": str(PROJECT)}})
    out = PROJECT / "cardiovascular_disease_prediction.ipynb"
    with open(out, "w") as fh:
        nbf.write(nb, fh)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
