# Project 9: Cardiovascular Disease Prediction [Advanced]

**Dataset:** Kaggle Cardiovascular Disease Dataset (sulianova/cardiovascular-disease-dataset) — 70,000 rows, 11 features, target `cardio` (1 = disease present, 0 = absent), disease rate 50.0% (balanced).

## 1. Objective

Predict cardiovascular disease from age, gender, height, weight, blood pressure, cholesterol, glucose and lifestyle habits (smoking, alcohol, physical activity), compare four classifiers on a large real-world dataset, and build a patient risk scoring system with Low / Medium / High bands.

## 2. Data cleaning

The CSV is semicolon-separated (`pd.read_csv(path, sep=';')`). The `id` column was dropped and age converted from days to years (`age / 365.25`). The raw data contains clear data-entry errors (e.g. systolic BP up to 16,020, height from 55 to 250 cm, weight from 10 to 200 kg), so impossible values were removed with deliberately generous thresholds that keep genuinely unusual but possible patients:

| Cleaning step | Rows removed | Rows remaining |
|---|---:|---:|
| Original dataset | 0 | 70,000 |
| Remove: ap_hi < ap_lo (systolic below diastolic) | 1,234 | 68,766 |
| Remove: ap_hi <= 0 or ap_lo <= 0 (negative/zero BP) | 22 | 68,744 |
| Remove: ap_hi > 250 or ap_hi < 70 | 36 | 68,708 |
| Remove: ap_lo < 40 or ap_lo > 150 | 40 | 68,668 |
| Remove: height < 120 cm or > 210 cm | 50 | 68,618 |
| Remove: weight < 35 kg or > 180 kg | 21 | 68,597 |
| Remove: BMI < 12 or > 70 | 3 | 68,594 |

In total 1,406 rows (2.01%) were removed, leaving 68,594 rows with a disease rate of 49.5%. Two engineered features were added: **BMI** = weight / (height in metres)² and a **blood-pressure category** (Normal / Elevated / Stage 1 / Stage 2 / Hypertensive crisis, AHA-style bands).

## 3. Exploratory data analysis

- **Age:** disease rate rises steadily with age, from 23.6% in the <40 group to 66.7% in the 60+ group.
- **Cholesterol:** the strongest categorical signal — 43.5% at normal level vs 76.3% when well above normal.
- **BMI:** 39.8% for normal BMI vs 62.5% for obese patients.
- **Smoking:** smokers show a *lower* raw disease rate (46.8%) than non-smokers (49.7%). This does not mean smoking protects the heart — smokers in this dataset are younger on average and smoking is self-reported, so age confounds the raw comparison. It is a good reminder that EDA shows association, not causation.

![EDA disease rates](charts/eda_disease_rates.png)

## 4. Modelling

A stratified 80/20 split gave 54,875 training and 13,719 test rows. Numeric features were scaled with `StandardScaler` and categorical features one-hot encoded, inside a pipeline fitted on the training data only (no leakage). Decision Tree and Random Forest were trained on the full training set; SVM (RBF) and KNN were trained on a random 15,000-row sample of the training set because they scale poorly to large data. Hyperparameters were tuned with `RandomizedSearchCV` (3-fold cross-validation, ROC-AUC). All models were evaluated on the same held-out test set. Training time below includes the full tuning search.

| Model | Trained on | Accuracy | ROC-AUC | Recall | Precision | F1 | Tuning + training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 54,875 | 73.49% | 0.7979 | 66.39% | 76.87% | 0.7125 | 110.0 s |
| Decision Tree | 54,875 | 73.05% | 0.7902 | 67.95% | 75.19% | 0.7139 | 14.1 s |
| SVM (RBF) | 15,000 | 71.78% | 0.7889 | 61.85% | 76.59% | 0.6844 | 79.8 s |
| KNN | 15,000 | 72.33% | 0.7840 | 66.60% | 74.72% | 0.7043 | 12.7 s |

**Best model: Random Forest** with 73.49% accuracy, ROC-AUC 0.7979 and recall 66.39% on the test set. Accuracy in the 72–74% range is expected for this dataset: the features are simple clinical measurements without ECG, imaging or detailed lab results, and some labels are noisy, so there is a natural ceiling on how well any model can do. Recall matters most in a screening context — missing a sick patient (false negative) is worse than a false alarm — which is why ROC-AUC and recall are reported alongside accuracy.

![ROC curves](charts/roc_curves.png)

![Confusion matrix](charts/confusion_matrix_best.png)

## 5. Patient risk scoring

Using the Random Forest predicted probabilities on the test set, patients were banded as **Low** (p < 0.35), **Medium** (0.35–0.65) and **High** (p > 0.65). The thresholds are symmetric around 0.50 and chosen for illustration/triage only — they are not clinical cut-offs.

| Risk band | Threshold | Patients | Share | Mean predicted probability | Observed disease rate |
|---|---|---:|---:|---:|---:|
| Low | p < 0.35 | 5,062 | 36.9% | 0.236 | 21.7% |
| Medium | 0.35 <= p <= 0.65 | 4,142 | 30.2% | 0.467 | 48.3% |
| High | p > 0.65 | 4,515 | 32.9% | 0.813 | 81.6% |

The bands separate patients well: the observed disease rate climbs from 21.7% in the Low band to 81.6% in the High band, close to the mean predicted probabilities, which suggests the scores are reasonably calibrated for ranking patients by risk.

![Risk bands](charts/risk_bands.png)

## 6. Top risk factors

Random Forest feature importances (one-hot columns grouped back to their original feature):

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | ap_hi | 29.1% |
| 2 | bp_category | 25.1% |
| 3 | ap_lo | 13.1% |
| 4 | age_years | 11.1% |
| 5 | cholesterol | 9.3% |
| 6 | bmi | 4.0% |
| 7 | weight | 3.2% |
| 8 | height | 1.9% |
| 9 | gluc | 1.4% |
| 10 | active | 0.7% |

The dominant predictors are **ap_hi, bp_category, ap_lo, age_years**. Systolic blood pressure and age carry most of the signal, followed by weight/BMI and cholesterol — consistent with known cardiovascular risk factors. Lifestyle flags (smoking, alcohol, activity) contribute little, likely because they are coarse self-reported binaries.

![Feature importance](charts/feature_importance.png)

## 7. Limitations

- **Not medical advice.** This is a student ML project. The risk score is not a diagnosis and must never replace a clinician's judgement, proper examination or validated risk tools.
- The dataset is a single historical sample with no information about how disease was confirmed; labels may be noisy.
- Cholesterol and glucose are only 3-level categories, and lifestyle habits are self-reported binaries, which limits accuracy.
- SVM and KNN were trained on a 15,000-row sample, so their scores are not directly comparable to full-data training; with more compute they might close some of the gap.
- Risk-band thresholds are illustrative, not clinically validated, and the model has not been tested on any external population.

## 8. Conclusion

After cleaning 70,000 records down to 68,594, engineering BMI and blood-pressure category, and tuning four classifiers, the Random Forest performed best with 73.49% accuracy and ROC-AUC 0.798 — in the expected 72–74% range for this real-world data. The Low/Medium/High risk bands separate observed disease rates clearly (21.7% → 81.6%), showing the model is useful for ranking patients by risk even though it is far from a diagnostic tool. Blood pressure, age, weight/BMI and cholesterol are the top risk factors.
