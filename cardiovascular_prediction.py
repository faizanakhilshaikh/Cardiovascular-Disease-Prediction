"""
Project 9: Cardiovascular Disease Prediction [Advanced]
========================================================

Predict cardiovascular disease (``cardio``: 1 = present, 0 = absent) from
age, gender, height, weight, blood pressure, cholesterol, glucose and
lifestyle habits, and build a simple Low / Medium / High patient risk
scoring system on the Kaggle Cardiovascular Disease dataset
(sulianova/cardiovascular-disease-dataset, 70,000 rows).

Pipeline (following the project specification step by step)
------------------------------------------------------------
1. Load the semicolon-separated CSV and drop ``id``.
2. Convert age from days to years.
3. Clean impossible values (see ``clean_data`` for the exact rules).
4. Feature engineering: BMI and a blood-pressure category.
5. EDA: disease rate by age group, cholesterol level, BMI category, smoking.
6. Stratified 80/20 train/test split; numeric features scaled
   (StandardScaler inside a ColumnTransformer, fitted on train only).
7. Decision Tree and Random Forest trained on the full training set;
   SVM (RBF SVC) and KNN trained on a random 15,000-row sample of the
   training set because they are slow on large data. All models are
   evaluated on the same held-out test set for a fair comparison.
8. Hyperparameters tuned with RandomizedSearchCV (3-fold CV, ROC-AUC);
   evaluated with accuracy, ROC-AUC, recall, precision, F1 and a
   confusion matrix. Tuning + training time is recorded per model.
9. Low / Medium / High risk bands from the best model's predicted
   probabilities, plus the top risk factors (feature importances).

Outputs are written to ``results/`` (CSV + JSON) and ``charts/`` (PNG).

IMPORTANT: This is a student machine-learning project. The risk score is
NOT a medical diagnosis and must not be used for clinical decisions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
SAMPLE_SIZE = 15_000  # for SVM / KNN (spec: 15,000-20,000 rows)

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age_years",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "bmi",
]
CATEGORICAL_FEATURES = ["gender", "cholesterol", "gluc", "bp_category"]
BINARY_FEATURES = ["smoke", "alco", "active"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET = "cardio"

# Risk-band thresholds on predicted probability of disease.
# Chosen symmetrically around 0.50 for illustration/triage only;
# they are NOT clinical cut-offs.
RISK_LOW_MAX = 0.35
RISK_MEDIUM_MAX = 0.65


# ---------------------------------------------------------------------------
# Step 1-2: Load and convert age
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Load the semicolon-separated CSV, drop id, convert age to years."""
    df = pd.read_csv(path, sep=";")
    df = df.drop(columns=["id"])
    df["age_years"] = df["age"] / 365.25
    df = df.drop(columns=["age"])
    return df


# ---------------------------------------------------------------------------
# Step 3: Clean impossible values
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove rows with physiologically impossible values.

    Rules (applied sequentially; counts recorded at each step):
      1. ap_hi < ap_lo                systolic below diastolic is impossible
      2. ap_hi <= 0 or ap_lo <= 0     negative / zero blood pressure
      3. ap_hi > 250 or ap_hi < 70    systolic outside a plausible range
      4. ap_lo < 40 or ap_lo > 150    diastolic outside a plausible range
      5. height < 120 or > 210 cm     extreme adult height (data has 55-250)
      6. weight < 35 or > 180 kg      extreme adult weight (data has 10-200)
      7. BMI < 12 or > 70             residual impossible height/weight combos

    Thresholds are deliberately generous: they remove data-entry errors
    (e.g. ap_hi = 16020) while keeping genuinely unusual but possible
    patients. Returns (clean_df, cleaning_summary_df).
    """
    rules = [
        ("ap_hi < ap_lo (systolic below diastolic)",
         lambda d: d["ap_hi"] < d["ap_lo"]),
        ("ap_hi <= 0 or ap_lo <= 0 (negative/zero BP)",
         lambda d: (d["ap_hi"] <= 0) | (d["ap_lo"] <= 0)),
        ("ap_hi > 250 or ap_hi < 70",
         lambda d: (d["ap_hi"] > 250) | (d["ap_hi"] < 70)),
        ("ap_lo < 40 or ap_lo > 150",
         lambda d: (d["ap_lo"] < 40) | (d["ap_lo"] > 150)),
        ("height < 120 cm or > 210 cm",
         lambda d: (d["height"] < 120) | (d["height"] > 210)),
        ("weight < 35 kg or > 180 kg",
         lambda d: (d["weight"] < 35) | (d["weight"] > 180)),
        ("BMI < 12 or > 70",
         lambda d: (d["weight"] / (d["height"] / 100) ** 2 < 12)
         | (d["weight"] / (d["height"] / 100) ** 2 > 70)),
    ]

    records = [{"step": "Original dataset", "rows_removed": 0,
                "rows_remaining": len(df)}]
    clean = df.copy()
    for name, rule in rules:
        mask = rule(clean)
        records.append({
            "step": f"Remove: {name}",
            "rows_removed": int(mask.sum()),
            "rows_remaining": int(len(clean) - mask.sum()),
        })
        clean = clean.loc[~mask].copy()

    return clean.reset_index(drop=True), pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Step 4: Feature engineering
# ---------------------------------------------------------------------------
def bp_category(ap_hi: pd.Series, ap_lo: pd.Series) -> pd.Series:
    """
    Blood-pressure category (based on AHA-style bands):
      0 Normal:           ap_hi < 120 and ap_lo < 80
      1 Elevated:         ap_hi 120-129 and ap_lo < 80
      2 Stage 1:          ap_hi 130-139 or ap_lo 80-89
      3 Stage 2:          ap_hi >= 140 or ap_lo >= 90
      4 Hypertensive crisis: ap_hi > 180 or ap_lo > 120
    """
    conditions = [
        (ap_hi > 180) | (ap_lo > 120),
        (ap_hi >= 140) | (ap_lo >= 90),
        ((ap_hi >= 130) & (ap_hi <= 139)) | ((ap_lo >= 80) & (ap_lo <= 89)),
        (ap_hi >= 120) & (ap_hi <= 129) & (ap_lo < 80),
    ]
    return pd.Series(
        np.select(conditions, [4, 3, 2, 1], default=0), index=ap_hi.index
    )


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add BMI and blood-pressure category."""
    df = df.copy()
    df["bmi"] = df["weight"] / (df["height"] / 100) ** 2
    df["bp_category"] = bp_category(df["ap_hi"], df["ap_lo"])
    return df


# ---------------------------------------------------------------------------
# Step 5: EDA
# ---------------------------------------------------------------------------
def eda_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Disease rate by age group, cholesterol, BMI category and smoking."""
    work = df.copy()
    work["age_group"] = pd.cut(
        work["age_years"], bins=[0, 40, 50, 60, 120],
        labels=["<40", "40-49", "50-59", "60+"], right=False,
    )
    work["bmi_category"] = pd.cut(
        work["bmi"], bins=[0, 18.5, 25, 30, 200],
        labels=["Underweight (<18.5)", "Normal (18.5-24.9)",
                "Overweight (25-29.9)", "Obese (>=30)"], right=False,
    )
    work["cholesterol_label"] = work["cholesterol"].map(
        {1: "1 Normal", 2: "2 Above normal", 3: "3 Well above normal"})
    work["smoke_label"] = work["smoke"].map({0: "Non-smoker", 1: "Smoker"})

    frames = []
    for factor, col in [
        ("Age group", "age_group"),
        ("Cholesterol", "cholesterol_label"),
        ("BMI category", "bmi_category"),
        ("Smoking", "smoke_label"),
    ]:
        grouped = (
            work.groupby(col, observed=True)[TARGET]
            .agg(patients="size", disease_cases="sum", disease_rate="mean")
            .reset_index()
            .rename(columns={col: "group"})
        )
        grouped.insert(0, "factor", factor)
        grouped["group"] = grouped["group"].astype(str)
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True)


def plot_eda(eda: pd.DataFrame, path: Path) -> None:
    factors = ["Age group", "Cholesterol", "BMI category", "Smoking"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, factor in zip(axes.ravel(), factors):
        sub = eda[eda["factor"] == factor]
        bars = ax.bar(sub["group"], sub["disease_rate"] * 100,
                      color="#c0392b", edgecolor="white")
        ax.set_title(f"Disease rate by {factor}")
        ax.set_ylabel("Disease rate (%)")
        ax.set_ylim(0, max(70, sub["disease_rate"].max() * 115))
        ax.tick_params(axis="x", rotation=20)
        for bar, rate, n in zip(bars, sub["disease_rate"],
                                sub["patients"]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1,
                    f"{rate:.1%}\nn={n:,}", ha="center", fontsize=8)
    fig.suptitle("Cardiovascular disease rate by risk factor (cleaned data)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Steps 6-8: Split, scale, train, tune, evaluate
# ---------------------------------------------------------------------------
def make_preprocessor() -> ColumnTransformer:
    """Scale numeric features, one-hot encode categoricals, pass binaries."""
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ]
    )


def model_specs() -> dict:
    """
    Model, RandomizedSearchCV parameter distribution, iterations, and
    whether it trains on the full training set or the 18k sample.
    """
    return {
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "params": {
                "model__max_depth": [None, 5, 8, 12, 16, 24],
                "model__min_samples_leaf": randint(1, 30),
                "model__criterion": ["gini", "entropy"],
            },
            "n_iter": 12,
            "sample": False,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
            "params": {
                "model__n_estimators": [150, 250],
                "model__max_depth": [None, 10, 16, 24],
                "model__min_samples_leaf": randint(1, 10),
                "model__max_features": ["sqrt", "log2"],
            },
            "n_iter": 6,
            "sample": False,
        },
        "SVM (RBF)": {
            "estimator": SVC(random_state=RANDOM_STATE),
            "params": {
                "model__C": loguniform(0.1, 10),
                "model__gamma": ["scale", "auto", 0.01, 0.05],
            },
            "n_iter": 6,
            "sample": True,
        },
        "KNN": {
            "estimator": KNeighborsClassifier(),
            "params": {
                "model__n_neighbors": [5, 11, 21, 31, 51, 75],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
            "n_iter": 8,
            "sample": True,
        },
    }


def predicted_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Probability of class 1 if available, else the decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def train_and_evaluate(X_train, y_train, X_test, y_test):
    """
    Tune + train every model, evaluate on the held-out test set.
    Returns (comparison_df, fitted_models, test_scores, confusion_matrices).
    """
    # Random sample of the TRAINING set for SVM/KNN (never from the test
    # set, so evaluation stays honest and comparable across models).
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_train), size=SAMPLE_SIZE, replace=False)
    X_sample = X_train.iloc[sample_idx]
    y_sample = y_train.iloc[sample_idx]

    rows, fitted, scores, matrices = [], {}, {}, {}
    for name, spec in model_specs().items():
        X_fit, y_fit = (X_sample, y_sample) if spec["sample"] \
            else (X_train, y_train)
        pipeline = Pipeline([
            ("prep", make_preprocessor()),
            ("model", spec["estimator"]),
        ])
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=spec["params"],
            n_iter=spec["n_iter"],
            cv=3,
            scoring="roc_auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        start = time.perf_counter()
        search.fit(X_fit, y_fit)
        train_seconds = time.perf_counter() - start

        best = search.best_estimator_
        y_pred = best.predict(X_test)
        y_score = predicted_scores(best, X_test)
        cm = confusion_matrix(y_test, y_pred)

        fitted[name] = best
        scores[name] = y_score
        matrices[name] = cm
        rows.append({
            "model": name,
            "trained_on_rows": len(X_fit),
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_score),
            "recall": recall_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "cv_roc_auc": search.best_score_,
            "tuning_training_seconds": round(train_seconds, 2),
            "best_params": json.dumps(
                {k.replace("model__", ""): str(v)
                 for k, v in search.best_params_.items()}),
        })
        print(f"{name:15s} acc={rows[-1]['accuracy']:.4f} "
              f"AUC={rows[-1]['roc_auc']:.4f} "
              f"recall={rows[-1]['recall']:.4f} "
              f"time={train_seconds:.1f}s")

    comparison = pd.DataFrame(rows).sort_values(
        "roc_auc", ascending=False).reset_index(drop=True)
    return comparison, fitted, scores, matrices


# ---------------------------------------------------------------------------
# Step 9: Risk bands and top risk factors
# ---------------------------------------------------------------------------
def risk_bands(y_test: pd.Series, probabilities: np.ndarray) -> pd.DataFrame:
    """Low / Medium / High bands with observed disease rate per band."""
    labels = np.select(
        [probabilities < RISK_LOW_MAX, probabilities <= RISK_MEDIUM_MAX],
        ["Low", "Medium"], default="High")
    frame = pd.DataFrame({"band": labels, "actual": y_test.values,
                          "probability": probabilities})
    order = ["Low", "Medium", "High"]
    summary = (
        frame.groupby("band")
        .agg(patients=("actual", "size"),
             mean_predicted_probability=("probability", "mean"),
             observed_disease_rate=("actual", "mean"))
        .reindex(order)
        .reset_index()
    )
    summary["share_of_patients"] = summary["patients"] / len(frame)
    summary["threshold"] = [
        f"p < {RISK_LOW_MAX:.2f}",
        f"{RISK_LOW_MAX:.2f} <= p <= {RISK_MEDIUM_MAX:.2f}",
        f"p > {RISK_MEDIUM_MAX:.2f}",
    ]
    return summary[["band", "threshold", "patients", "share_of_patients",
                    "mean_predicted_probability", "observed_disease_rate"]]


def feature_importances(model: Pipeline) -> pd.DataFrame:
    """
    Impurity-based importances from a tree model, with one-hot columns
    grouped back to their original feature (e.g. cholesterol_3 ->
    cholesterol) so the ranking reads as clinical risk factors.
    """
    prep = model.named_steps["prep"]
    estimator = model.named_steps["model"]
    names = list(prep.get_feature_names_out())
    importances = estimator.feature_importances_

    def original(transformed: str) -> str:
        # Names look like num__ap_hi, cat__cholesterol_3, bin__smoke
        base = transformed.split("__", 1)[1]
        for cat in CATEGORICAL_FEATURES:
            if base.startswith(cat + "_"):
                return cat
        return base

    frame = pd.DataFrame({
        "feature": [original(n) for n in names],
        "importance": importances,
    })
    grouped = (frame.groupby("feature")["importance"].sum()
               .sort_values(ascending=False).reset_index())
    grouped["importance_pct"] = grouped["importance"] * 100
    return grouped


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_roc(y_test, scores: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(y_test, score)
        auc = roc_auc_score(y_test, score)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC curves - held-out test set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, model_name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No disease", "Disease"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix - {model_name} (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(importance: pd.DataFrame, path: Path) -> None:
    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top["feature"], top["importance_pct"], color="#2471a3")
    ax.set_xlabel("Share of total feature importance (%)")
    ax.set_title("Top risk factors (Random Forest feature importance)")
    for i, value in enumerate(top["importance_pct"]):
        ax.text(value + 0.3, i, f"{value:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, top["importance_pct"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_risk_bands(bands: pd.DataFrame, path: Path) -> None:
    colors = {"Low": "#27ae60", "Medium": "#f39c12", "High": "#c0392b"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(bands["band"], bands["patients"],
                color=[colors[b] for b in bands["band"]])
    axes[0].set_title("Patients per risk band (test set)")
    axes[0].set_ylabel("Patients")
    axes[0].set_ylim(0, bands["patients"].max() * 1.15)
    for i, n in enumerate(bands["patients"]):
        axes[0].text(i, n + 120, f"{n:,}", ha="center", fontsize=9)

    axes[1].bar(bands["band"], bands["observed_disease_rate"] * 100,
                color=[colors[b] for b in bands["band"]])
    axes[1].set_title("Observed disease rate per risk band")
    axes[1].set_ylabel("Observed disease rate (%)")
    axes[1].set_ylim(0, 100)
    for i, rate in enumerate(bands["observed_disease_rate"]):
        axes[1].text(i, rate * 100 + 2, f"{rate:.1%}",
                     ha="center", fontsize=10, fontweight="bold")
    fig.suptitle("Patient risk scoring: Low / Medium / High bands",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    project_dir = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path,
                        default=project_dir / "data" / "cardio_train.csv")
    parser.add_argument("--results", type=Path,
                        default=project_dir / "results")
    parser.add_argument("--charts", type=Path,
                        default=project_dir / "charts")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    args.charts.mkdir(parents=True, exist_ok=True)

    # Steps 1-4: load, age conversion, cleaning, feature engineering
    raw = load_data(args.data)
    print(f"Loaded {len(raw):,} rows, {raw.shape[1]} columns "
          f"(id dropped, age converted to years)")
    print(f"Target balance: disease rate = {raw[TARGET].mean():.1%}")

    cleaned, cleaning = clean_data(raw)
    cleaned = add_features(cleaned)
    print(cleaning.to_string(index=False))
    print(f"Cleaned dataset: {len(cleaned):,} rows, "
          f"disease rate = {cleaned[TARGET].mean():.1%}")
    cleaning.to_csv(args.results / "cleaning_summary.csv", index=False)

    # Step 5: EDA
    eda = eda_summary(cleaned)
    eda.to_csv(args.results / "eda_summary.csv", index=False)
    plot_eda(eda, args.charts / "eda_disease_rates.png")
    print(eda.to_string(index=False))

    # Step 6: stratified 80/20 split (scaling happens inside pipelines)
    X = cleaned[FEATURES]
    y = cleaned[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows "
          f"(stratified 80/20)")

    # Steps 7-8: train, tune, evaluate, record training time
    comparison, fitted, scores, matrices = train_and_evaluate(
        X_train, y_train, X_test, y_test)
    comparison.to_csv(args.results / "model_comparison.csv", index=False)
    print(comparison.drop(columns=["best_params"]).to_string(index=False))

    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    print(f"Best model by ROC-AUC: {best_name}")

    # Confusion matrices for every model (long format)
    cm_rows = []
    for name, cm in matrices.items():
        tn, fp, fn, tp = cm.ravel()
        cm_rows.append({"model": name, "true_negative": tn,
                        "false_positive": fp, "false_negative": fn,
                        "true_positive": tp})
    pd.DataFrame(cm_rows).to_csv(
        args.results / "confusion_matrices.csv", index=False)

    plot_roc(y_test, scores, args.charts / "roc_curves.png")
    plot_confusion(matrices[best_name], best_name,
                   args.charts / "confusion_matrix_best.png")

    # Step 9: risk bands from the best model's probabilities.
    # (If the best model had no predict_proba, fall back to Random Forest,
    # which always provides calibrated-enough probabilities for banding.)
    if hasattr(best_model, "predict_proba"):
        risk_model_name, risk_model = best_name, best_model
    else:
        risk_model_name = "Random Forest"
        risk_model = fitted[risk_model_name]
    probabilities = risk_model.predict_proba(X_test)[:, 1]
    bands = risk_bands(y_test, probabilities)
    bands.to_csv(args.results / "risk_bands.csv", index=False)
    plot_risk_bands(bands, args.charts / "risk_bands.png")
    print(bands.to_string(index=False))

    # Top risk factors from the Random Forest
    importance = feature_importances(fitted["Random Forest"])
    importance.to_csv(args.results / "feature_importance.csv", index=False)
    plot_importance(importance, args.charts / "feature_importance.png")
    print(importance.to_string(index=False))

    # Machine-readable summary used by the report generator
    summary = {
        "rows_original": int(len(raw)),
        "rows_cleaned": int(len(cleaned)),
        "rows_removed": int(len(raw) - len(cleaned)),
        "disease_rate_original": float(raw[TARGET].mean()),
        "disease_rate_cleaned": float(cleaned[TARGET].mean()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "sample_rows_svm_knn": SAMPLE_SIZE,
        "cleaning": cleaning.to_dict("records"),
        "eda": eda.to_dict("records"),
        "models": comparison.to_dict("records"),
        "best_model": best_name,
        "risk_model": risk_model_name,
        "risk_thresholds": {"low_max": RISK_LOW_MAX,
                            "medium_max": RISK_MEDIUM_MAX},
        "risk_bands": bands.to_dict("records"),
        "feature_importance": importance.to_dict("records"),
        "confusion_matrices": cm_rows,
    }
    with open(args.results / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    print(f"\nResults saved to {args.results}")
    print(f"Charts saved to  {args.charts}")


if __name__ == "__main__":
    main()
