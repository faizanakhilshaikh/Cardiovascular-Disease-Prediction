"""
Build report.pdf and report.md from results/summary.json.

Every number in the report comes from the actual pipeline run
(cardiovascular_prediction.py), so the report can never drift from
the saved CSV outputs. Run the main script first, then this one.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "results"
CHARTS = PROJECT / "charts"


def load_summary() -> dict:
    with open(RESULTS / "summary.json") as fh:
        return json.load(fh)


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def eda_lookup(summary: dict, factor: str) -> list[dict]:
    return [r for r in summary["eda"] if r["factor"] == factor]


def build_markdown(s: dict) -> str:
    models = s["models"]
    best = next(m for m in models if m["model"] == s["best_model"])
    bands = s["risk_bands"]
    importance = s["feature_importance"]
    age = eda_lookup(s, "Age group")
    chol = eda_lookup(s, "Cholesterol")
    bmi = eda_lookup(s, "BMI category")
    smoke = eda_lookup(s, "Smoking")

    lines = []
    lines.append("# Project 9: Cardiovascular Disease Prediction [Advanced]\n")
    lines.append(
        "**Dataset:** Kaggle Cardiovascular Disease Dataset "
        "(sulianova/cardiovascular-disease-dataset) — "
        f"{s['rows_original']:,} rows, 11 features, target `cardio` "
        f"(1 = disease present, 0 = absent), disease rate "
        f"{pct(s['disease_rate_original'])} (balanced).\n")

    lines.append("## 1. Objective\n")
    lines.append(
        "Predict cardiovascular disease from age, gender, height, weight, "
        "blood pressure, cholesterol, glucose and lifestyle habits "
        "(smoking, alcohol, physical activity), compare four classifiers "
        "on a large real-world dataset, and build a patient risk scoring "
        "system with Low / Medium / High bands.\n")

    lines.append("## 2. Data cleaning\n")
    lines.append(
        "The CSV is semicolon-separated (`pd.read_csv(path, sep=';')`). "
        "The `id` column was dropped and age converted from days to years "
        "(`age / 365.25`). The raw data contains clear data-entry errors "
        "(e.g. systolic BP up to 16,020, height from 55 to 250 cm, weight "
        "from 10 to 200 kg), so impossible values were removed with "
        "deliberately generous thresholds that keep genuinely unusual but "
        "possible patients:\n")
    lines.append("| Cleaning step | Rows removed | Rows remaining |")
    lines.append("|---|---:|---:|")
    for row in s["cleaning"]:
        lines.append(f"| {row['step']} | {row['rows_removed']:,} | "
                     f"{row['rows_remaining']:,} |")
    lines.append(
        f"\nIn total {s['rows_removed']:,} rows "
        f"({pct(s['rows_removed'] / s['rows_original'], 2)}) were removed, "
        f"leaving {s['rows_cleaned']:,} rows with a disease rate of "
        f"{pct(s['disease_rate_cleaned'])}. Two engineered features were "
        "added: **BMI** = weight / (height in metres)² and a "
        "**blood-pressure category** (Normal / Elevated / Stage 1 / "
        "Stage 2 / Hypertensive crisis, AHA-style bands).\n")

    lines.append("## 3. Exploratory data analysis\n")
    lines.append(
        f"- **Age:** disease rate rises steadily with age, from "
        f"{pct(age[0]['disease_rate'])} in the {age[0]['group']} group to "
        f"{pct(age[-1]['disease_rate'])} in the {age[-1]['group']} group.\n"
        f"- **Cholesterol:** the strongest categorical signal — "
        f"{pct(chol[0]['disease_rate'])} at normal level vs "
        f"{pct(chol[-1]['disease_rate'])} when well above normal.\n"
        f"- **BMI:** {pct(bmi[1]['disease_rate'])} for normal BMI vs "
        f"{pct(bmi[-1]['disease_rate'])} for obese patients.\n"
        f"- **Smoking:** smokers show a *lower* raw disease rate "
        f"({pct(smoke[1]['disease_rate'])}) than non-smokers "
        f"({pct(smoke[0]['disease_rate'])}). This does not mean smoking "
        "protects the heart — smokers in this dataset are younger on "
        "average and smoking is self-reported, so age confounds the raw "
        "comparison. It is a good reminder that EDA shows association, "
        "not causation.\n")
    lines.append("![EDA disease rates](charts/eda_disease_rates.png)\n")

    lines.append("## 4. Modelling\n")
    lines.append(
        f"A stratified 80/20 split gave {s['train_rows']:,} training and "
        f"{s['test_rows']:,} test rows. Numeric features were scaled with "
        "`StandardScaler` and categorical features one-hot encoded, inside "
        "a pipeline fitted on the training data only (no leakage). "
        "Decision Tree and Random Forest were trained on the full training "
        f"set; SVM (RBF) and KNN were trained on a random "
        f"{s['sample_rows_svm_knn']:,}-row sample of the training set "
        "because they scale poorly to large data. Hyperparameters were "
        "tuned with `RandomizedSearchCV` (3-fold cross-validation, "
        "ROC-AUC). All models were evaluated on the same held-out test "
        "set. Training time below includes the full tuning search.\n")
    lines.append("| Model | Trained on | Accuracy | ROC-AUC | Recall | "
                 "Precision | F1 | Tuning + training time |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        lines.append(
            f"| {m['model']} | {m['trained_on_rows']:,} | "
            f"{pct(m['accuracy'], 2)} | {m['roc_auc']:.4f} | "
            f"{pct(m['recall'], 2)} | {pct(m['precision'], 2)} | "
            f"{m['f1']:.4f} | {m['tuning_training_seconds']:.1f} s |")
    lines.append(
        f"\n**Best model: {s['best_model']}** with "
        f"{pct(best['accuracy'], 2)} accuracy, ROC-AUC "
        f"{best['roc_auc']:.4f} and recall {pct(best['recall'], 2)} on "
        "the test set. Accuracy in the 72–74% range is expected for this "
        "dataset: the features are simple clinical measurements without "
        "ECG, imaging or detailed lab results, and some labels are noisy, "
        "so there is a natural ceiling on how well any model can do. "
        "Recall matters most in a screening context — missing a sick "
        "patient (false negative) is worse than a false alarm — which is "
        "why ROC-AUC and recall are reported alongside accuracy.\n")
    lines.append("![ROC curves](charts/roc_curves.png)\n")
    lines.append("![Confusion matrix](charts/confusion_matrix_best.png)\n")

    lines.append("## 5. Patient risk scoring\n")
    lines.append(
        f"Using the {s['risk_model']} predicted probabilities on the test "
        f"set, patients were banded as **Low** "
        f"(p < {s['risk_thresholds']['low_max']:.2f}), **Medium** "
        f"({s['risk_thresholds']['low_max']:.2f}–"
        f"{s['risk_thresholds']['medium_max']:.2f}) and **High** "
        f"(p > {s['risk_thresholds']['medium_max']:.2f}). The thresholds "
        "are symmetric around 0.50 and chosen for illustration/triage "
        "only — they are not clinical cut-offs.\n")
    lines.append("| Risk band | Threshold | Patients | Share | Mean "
                 "predicted probability | Observed disease rate |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for b in bands:
        lines.append(
            f"| {b['band']} | {b['threshold']} | {b['patients']:,} | "
            f"{pct(b['share_of_patients'])} | "
            f"{b['mean_predicted_probability']:.3f} | "
            f"{pct(b['observed_disease_rate'])} |")
    lines.append(
        "\nThe bands separate patients well: the observed disease rate "
        f"climbs from {pct(bands[0]['observed_disease_rate'])} in the Low "
        f"band to {pct(bands[-1]['observed_disease_rate'])} in the High "
        "band, close to the mean predicted probabilities, which suggests "
        "the scores are reasonably calibrated for ranking patients by "
        "risk.\n")
    lines.append("![Risk bands](charts/risk_bands.png)\n")

    lines.append("## 6. Top risk factors\n")
    lines.append("Random Forest feature importances (one-hot columns "
                 "grouped back to their original feature):\n")
    lines.append("| Rank | Feature | Importance |")
    lines.append("|---:|---|---:|")
    for i, row in enumerate(importance[:10], start=1):
        lines.append(f"| {i} | {row['feature']} | "
                     f"{row['importance_pct']:.1f}% |")
    top_names = ", ".join(r["feature"] for r in importance[:4])
    lines.append(
        f"\nThe dominant predictors are **{top_names}**. Systolic blood "
        "pressure and age carry most of the signal, followed by weight/BMI "
        "and cholesterol — consistent with known cardiovascular risk "
        "factors. Lifestyle flags (smoking, alcohol, activity) contribute "
        "little, likely because they are coarse self-reported binaries.\n")
    lines.append("![Feature importance](charts/feature_importance.png)\n")

    lines.append("## 7. Limitations\n")
    lines.append(
        "- **Not medical advice.** This is a student ML project. The risk "
        "score is not a diagnosis and must never replace a clinician's "
        "judgement, proper examination or validated risk tools.\n"
        "- The dataset is a single historical sample with no information "
        "about how disease was confirmed; labels may be noisy.\n"
        "- Cholesterol and glucose are only 3-level categories, and "
        "lifestyle habits are self-reported binaries, which limits "
        "accuracy.\n"
        f"- SVM and KNN were trained on a {s['sample_rows_svm_knn']:,}-row sample, so their "
        "scores are not directly comparable to full-data training; with "
        "more compute they might close some of the gap.\n"
        "- Risk-band thresholds are illustrative, not clinically "
        "validated, and the model has not been tested on any external "
        "population.\n")

    lines.append("## 8. Conclusion\n")
    lines.append(
        f"After cleaning {s['rows_original']:,} records down to "
        f"{s['rows_cleaned']:,}, engineering BMI and blood-pressure "
        f"category, and tuning four classifiers, the {s['best_model']} "
        f"performed best with {pct(best['accuracy'], 2)} accuracy and "
        f"ROC-AUC {best['roc_auc']:.3f} — in the expected 72–74% range "
        "for this real-world data. The Low/Medium/High risk bands "
        "separate observed disease rates clearly "
        f"({pct(bands[0]['observed_disease_rate'])} → "
        f"{pct(bands[-1]['observed_disease_rate'])}), showing the model "
        "is useful for ranking patients by risk even though it is far "
        "from a diagnostic tool. Blood pressure, age, weight/BMI and "
        "cholesterol are the top risk factors.\n")

    return "\n".join(lines)


def build_pdf(s: dict, md_text: str) -> None:
    """Render a clean PDF with reportlab, reusing the markdown content."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title2", parent=styles["Title"], fontSize=19,
                           leading=23, textColor=colors.HexColor("#922b21"))
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14,
                        leading=17, textColor=colors.HexColor("#922b21"),
                        spaceBefore=14, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10.5,
                          leading=15, spaceAfter=7)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=14,
                            bulletIndent=4, spaceAfter=4)
    cell = ParagraphStyle("Cell", parent=body, fontSize=9, leading=11,
                          spaceAfter=0)
    cell_b = ParagraphStyle("CellB", parent=cell, fontName="Helvetica-Bold",
                            textColor=colors.white)

    def esc(text: str) -> str:
        return (text.replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;"))

    def rich(text: str) -> str:
        # Minimal markdown -> reportlab markup: **bold**, `code`
        import re
        text = esc(text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", text)
        return text

    story = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(rich(line[2:]), title))
            story.append(Spacer(1, 4 * mm))
        elif line.startswith("## "):
            story.append(Paragraph(rich(line[3:]), h1))
        elif line.startswith("!["):
            img_path = PROJECT / line[line.index("(") + 1:line.index(")")]
            if img_path.exists():
                story.append(Image(str(img_path), width=165 * mm,
                                   height=165 * mm * 0.62,
                                   kind="proportional"))
                story.append(Spacer(1, 3 * mm))
        elif line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = []
            for j, tl in enumerate(table_lines):
                if set(tl) <= set("|-: "):
                    continue
                cells = [c.strip() for c in tl.strip("|").split("|")]
                style = cell_b if j == 0 else cell
                rows.append([Paragraph(rich(c), style) for c in cells])
            table = Table(rows, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#922b21")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#fdedec")]),
                ("GRID", (0, 0), (-1, -1), 0.4,
                 colors.HexColor("#d5d8dc")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(table)
            story.append(Spacer(1, 3 * mm))
            continue
        elif line.startswith("- "):
            story.append(Paragraph(rich(line[2:]), bullet,
                                   bulletText="•"))
        else:
            story.append(Paragraph(rich(line), body))
        i += 1

    doc = SimpleDocTemplate(
        str(PROJECT / "report.pdf"), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
        title="Project 9: Cardiovascular Disease Prediction",
        author="Faizan",
    )
    doc.build(story)


def main() -> None:
    summary = load_summary()
    md = build_markdown(summary)
    (PROJECT / "report.md").write_text(md)
    print("Wrote report.md")
    build_pdf(summary, md)
    print("Wrote report.pdf")


if __name__ == "__main__":
    main()
