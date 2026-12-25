# Project 9: Cardiovascular Disease Prediction [Advanced]

Predict cardiovascular disease (`cardio`: 1 = disease present, 0 = absent)
from age, gender, height, weight, blood pressure, cholesterol, glucose and
lifestyle habits, and build a Low / Medium / High patient risk scoring
system on a large real-world dataset (70,000 rows, 11 features, balanced
target at about 50% each).

**Dataset:** [Kaggle — Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
Download `cardio_train.csv` from Kaggle and place it in `data/`
(semicolon-separated). The dataset itself is not included in this
repository.

> ⚠️ Student machine-learning project only. The risk score is **not** a
> medical diagnosis and must not be used for clinical decisions.

## How to run

```bash
cd cardiovascular-disease-prediction
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Main pipeline: cleaning, EDA, training, tuning, evaluation, risk bands
python cardiovascular_prediction.py

# Regenerate the PDF report from results/summary.json
python make_report.py

# Optional: rebuild + execute the notebook
python build_notebook.py
jupyter notebook cardiovascular_disease_prediction.ipynb
```

The main script takes a few minutes (RandomizedSearchCV tuning for four
models). Decision Tree and Random Forest train on the full training set;
SVM (RBF) and KNN train on a random 15,000-row sample of the training set
because they are slow on large data. All models are evaluated on the same
held-out, stratified 20% test set.

## What the pipeline does

1. Loads the CSV with `pd.read_csv(path, sep=';')` and drops `id`.
2. Converts age from days to years (`age / 365.25`).
3. Cleans impossible values: `ap_hi < ap_lo`, negative/zero blood
   pressure, `ap_hi > 250` or `< 70`, `ap_lo < 40` or `> 150`,
   height outside 120–210 cm, weight outside 35–180 kg, BMI outside
   12–70. Row counts at each step are saved to
   `results/cleaning_summary.csv`.
4. Feature engineering: `BMI = weight / (height in metres)²` and a
   blood-pressure category (Normal / Elevated / Stage 1 / Stage 2 /
   Hypertensive crisis).
5. EDA: disease rate by age group, cholesterol level, BMI category and
   smoking (`results/eda_summary.csv`, `charts/eda_disease_rates.png`).
6. Stratified 80/20 split; numeric features scaled with `StandardScaler`
   (inside a pipeline, fitted on train only), categoricals one-hot encoded.
7. Trains Decision Tree + Random Forest (full data) and SVM + KNN
   (15,000-row sample).
8. Tunes with `RandomizedSearchCV` (3-fold CV, ROC-AUC); evaluates with
   accuracy, ROC-AUC, recall, precision, F1 and confusion matrices.
   Tuning + training time per model is recorded in the comparison table.
9. Creates Low (`p < 0.35`) / Medium (`0.35–0.65`) / High (`p > 0.65`)
   risk bands from the best model's predicted probabilities and ranks the
   top risk factors by Random Forest feature importance.

Expected accuracy is around **72–74%** — normal for this real-world
dataset, and a good discussion point in the report.

## Files

| File | Description |
|---|---|
| `cardiovascular_prediction.py` | Main runnable pipeline (all 9 steps) |
| `cardiovascular_disease_prediction.ipynb` | Notebook version with explanations and outputs |
| `make_report.py` | Builds `report.pdf` from the real run outputs |
| `build_notebook.py` | Rebuilds and executes the notebook |
| `report.pdf` / `report.md` | Project report |
| `data/cardio_train.csv` | Dataset (semicolon-separated) |
| `results/model_comparison.csv` | Accuracy, ROC-AUC, recall, training time, best params |
| `results/cleaning_summary.csv` | Rows removed at each cleaning step |
| `results/eda_summary.csv` | Disease rates by age / cholesterol / BMI / smoking |
| `results/risk_bands.csv` | Risk-band sizes and observed disease rates |
| `results/feature_importance.csv` | Top risk factors |
| `results/confusion_matrices.csv` | TN / FP / FN / TP per model |
| `results/summary.json` | All key numbers in one place |
| `charts/*.png` | EDA, ROC curves, confusion matrix, feature importance, risk bands |
| `requirements.txt` | Python dependencies |
