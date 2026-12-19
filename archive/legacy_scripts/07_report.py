# -*- coding: utf-8 -*-
"""Step 7: build the all-English final-project report PDF with reportlab."""
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, KeepTogether)

BASE = Path(r"C:\Users\DELL\Desktop\交换课程项目")
WORK = BASE / "FinalProject_work"
FIG = WORK / "figures"
OUT = BASE / "FinalProject_Report.pdf"

base = json.loads((WORK / "baseline_results.json").read_text(encoding="utf-8"))
det = json.loads((WORK / "detector_results.json").read_text(encoding="utf-8"))
tune = json.loads((WORK / "tuning_results.json").read_text(encoding="utf-8"))
fin = json.loads((WORK / "final_results.json").read_text(encoding="utf-8"))
B, M = fin["models"]["BDT"], fin["models"]["MLP"]

ss = getSampleStyleSheet()
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=17, leading=21, spaceAfter=6)
SUB = ParagraphStyle("S", parent=ss["Normal"], fontSize=10.5, leading=14, textColor=colors.HexColor("#444444"), alignment=1)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1a3c5e"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2a5a8a"))
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14.5, spaceAfter=6, alignment=4)
CAP = ParagraphStyle("C", parent=ss["Normal"], fontSize=8.8, leading=11.5, textColor=colors.HexColor("#555555"), alignment=1, spaceAfter=8)
SMALL = ParagraphStyle("SM", parent=ss["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#666666"))

story = []

def fig(name, caption, max_w=17.2 * cm, max_h=11.8 * cm):
    p = FIG / name
    iw, ih = PILImage.open(p).size
    scale = min(max_w / iw, max_h / ih)
    img = Image(str(p), width=iw * scale, height=ih * scale)
    story.append(KeepTogether([img, Spacer(1, 3), Paragraph(caption, CAP)]))

def para(t, style=BODY):
    story.append(Paragraph(t, style))

def heading(t, lvl=1):
    story.append(Paragraph(t, H1 if lvl == 1 else H2))

def table(data, widths, header=True, fs=9):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    cmds = [("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), fs),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3c5e")),
                 ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                 ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fa")])]
    t.setStyle(TableStyle(cmds))
    story.append(t)
    story.append(Spacer(1, 8))

# ============================ TITLE ============================
para("Final Project Report", TITLE)
para("Comparing a Boosted Decision Tree and a Multilayer Perceptron<br/>for Hourly Bike-Rental Demand Prediction", SUB)
Spacer(1, 4)
para("Introduction to Data Analysis and Machine Learning with Python &nbsp;|&nbsp; December 2026", SUB)
story.append(Spacer(1, 10))

para("<b>Abstract.</b> Two regressors available in scikit-learn &mdash; a histogram-based boosted decision tree "
     "(<i>HistGradientBoostingRegressor</i>, BDT) and a feed-forward neural network (<i>MLPRegressor</i>, MLP) &mdash; "
     "are compared on the hourly bike-sharing dataset with target <i>cnt</i>. After a full integrity audit, the "
     "predicted-vs-actual diagnosis revealed a planted multiplicative corruption (a subset of target values inflated "
     "by a factor of 8); 135 corrupted rows and 2 exact duplicates were removed (137 of 17,379 rows, 0.79%). "
     "Hyperparameters were tuned on a chronological validation split and the two models were configured to consume "
     "matched training time (7.41 s vs 7.90 s). On the held-out future test period the BDT generalizes better "
     f"(test MSE {B['mse_test']:.0f}, R<super>2</super> {B['r2_test']:.3f}) than the MLP "
     f"(test MSE {M['mse_test']:.0f}, R<super>2</super> {M['r2_test']:.3f}), while the MLP shows the stronger "
     "overfitting signature (lower training error but a larger train-to-test gap).")

# ============================ 1. OBJECTIVE ============================
heading("1. Objective and Workflow")
para("The goal is to predict the total number of bike rentals in a given hour (<i>cnt</i>) from calendar and weather "
     "features, and to compare two regressor families in terms of accuracy, training cost and generalization. The "
     "workflow follows the assignment: (i) load and audit the data; (ii) plot every feature and the target; "
     "(iii) fit baseline models and inspect predicted-vs-actual plots for data problems; (iv) remove un-fittable "
     "outliers; (v) tune hyperparameters and match training times; (vi) evaluate on training and test sets and "
     "summarize the comparison.")

# ============================ 2. DATA ============================
heading("2. Data Loading and Integrity Audit")
para("The file <i>FinalProject_data.csv</i> was read into a pandas DataFrame. It contains <b>17,379 rows and 13 "
     "columns</b>: eight categorical/discrete features (<i>season, yr, mnth, hr, holiday, weekday, workingday, "
     "weathersit</i>), four continuous normalized weather features (<i>temp, atemp, hum, windspeed</i>) and the "
     "target <i>cnt</i>. The identifier/date columns mentioned in the hand-out are absent from this file, so no "
     "identifier is used as a predictor. There are <b>no missing values</b> in any column.")
para("A chronological calendar was reconstructed from the hour and weekday signals (a new day starts when the hour "
     "wraps or the weekday advances). It spans <b>731 days, 2011-01-01 to 2012-12-31</b>, and is fully self-consistent: "
     "weekday, month, year and the working-day rule agree with the calendar for every row; holidays match the US "
     "federal holiday schedule; season codes switch at the equinoxes/solstices. A few days have missing hours "
     "(notably the Hurricane Sandy period in late October 2012), which is a property of the original recording, not "
     "an error. Two quirks were noted and retained: 22 rows on 2011-03-10 have <i>hum</i>=0 (a known missing-data day, "
     "0.13% of rows), and a handful of identical feature rows recur about a week apart with different counts "
     "(legitimate repeated conditions). <b>Two rows are exact full duplicates</b> and were removed (keep-first).")

table([
    ["Check", "Result"],
    ["Shape (rows x columns)", "17,379 x 13"],
    ["Missing values", "0 in every column"],
    ["Category codes in valid range", "all 8 categorical features valid"],
    ["Continuous features in [0,1]", "temp/atemp/hum/windspeed all in range"],
    ["Exact duplicate rows", "2 (removed, keep-first)"],
    ["Calendar consistency", "731 days; weekday/month/year/workingday fully consistent"],
    ["Target range (raw)", "1 to 6,712 (max far above the clean ceiling ~977)"],
], [6.0 * cm, 11.2 * cm])
para("Table 1. Data integrity summary.", CAP)

# ============================ 3. EDA ============================
heading("3. Exploratory Data Analysis")
para("All twelve features and the target were plotted and inspected. The categorical features take only their "
     "documented codes; the continuous features are bounded and smooth. The target is strongly structured by hour "
     "of day (commuting peaks at ~8 h and ~17-18 h on working days), by season and by year (demand grows from 2011 "
     "to 2012), and is suppressed by adverse weather. The raw target histogram, however, has a thin tail extending "
     "to 6,712 that is disconnected from the bulk (99.9th percentile ~3,796) &mdash; the first hint of corrupted "
     "target values.")
fig("fig01_all_distributions.png", "Figure 1. Distributions of all features and the target (raw data). Categorical "
    "features show only valid codes; the target shows a sparse extreme tail beyond the main bulk.")
fig("fig02_time_series.png", "Figure 2. Target and continuous weather features in chronological order. Demand rises "
    "from 2011 to 2012; isolated tall spikes in cnt stand out against the seasonal pattern.")
fig("fig04_cnt_by_category.png", "Figure 3. cnt by categorical feature. Hour-of-day and working-day structure is "
    "clear; extreme outliers appear as isolated points above every box.")

# ============================ 4. BASELINE & DIAGNOSIS ============================
heading("4. Baseline Models and Predicted-vs-Actual Diagnosis")
para("Preprocessing follows the starter notebook exactly: the eight categorical features are one-hot encoded and "
     "the four continuous features are standardized, with the scaler and encoder fit on the training portion only "
     "to avoid leakage. Rows are split chronologically (shuffle=False), 80% train / 20% test, giving 13,903 training "
     "and 3,476 test rows on the raw data and 61 processed features. The starter hyperparameters were used for the "
     "baseline.")
table([
    ["Model (baseline)", "Train time (s)", "MSE train", "MSE test"],
    ["BDT (lr=0.02, depth=4, iter=100)", f"{base['BDT']['fit_time_s']:.3f}", f"{base['BDT']['mse_train']:.0f}", f"{base['BDT']['mse_test']:.0f}"],
    ["MLP (8x8, iter=20)", f"{base['MLP']['fit_time_s']:.3f}", f"{base['MLP']['mse_train']:.0f}", f"{base['MLP']['mse_test']:.0f}"],
], [7.0 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm])
para("Table 2. Baseline performance on the raw (uncleaned) data. Both MSE values are dominated by a few gross "
     "outliers.", CAP)
para("The predicted-vs-actual scatter plots contain a striking <b>unexpected feature</b>: besides the main cloud "
     "along the identity line (actual counts up to ~977), a sparse horizontal trail of points has small predicted "
     "values but actual values reaching 6,712. These points satisfy <b>actual &asymp; 8 &times; predicted</b>. "
     "Investigation confirms a planted multiplicative corruption of the target: all 94 rows with cnt&gt;977 are "
     "exactly divisible by 8, and dividing them by 8 returns values (123-839) that lie inside the clean range. The "
     "probability of 94 independent counts all being divisible by 8 is (1/8)<super>94</super>, so this is not chance.")
fig("fig05_bdt_baseline_pred_vs_actual.png", "Figure 4. Baseline BDT predicted vs actual (raw data). The horizontal "
    "trail at low prediction / very high actual is the x8-corruption signature; it inflates the axis and the MSE.")

# ============================ 5. OUTLIERS ============================
heading("5. Outlier Identification and Removal")
para("To catch corrupted rows whose inflated value still falls below 977, a robust BDT was fit after excluding the "
     "94 obvious rows, and the residual ratio actual/prediction was examined. In the high-count, high-ratio region "
     f"(cnt&ge;120 and ratio&gt;3.5) there are {det['high_count_high_ratio_region_n']} rows, of which "
     f"<b>{det['region_div8_count']} ({det['region_div8_fraction']*100:.1f}%) are divisible by 8</b>, versus a natural "
     f"divisibility rate of only {det['bulk_div8_rate_cnt_ge120']*100:.1f}% in the bulk. This overwhelming enrichment "
     "identifies the hidden corrupted rows. A row was flagged when cnt is divisible by 8, cnt&ge;120, ratio&gt;3.5, "
     "and cnt/8 lands in a plausible band around the robust prediction.")
para(f"In total <b>{det['n_removed_total_cnt']} corrupted rows</b> (94 obvious + {det['n_hidden_flagged']} hidden) "
     "were removed, together with the 2 exact duplicates, i.e. <b>137 rows (0.79%)</b>, leaving <b>17,242 clean "
     "rows</b>. Two high-count rows that are <i>not</i> divisible by 8 (cnt=597 and cnt=283) were deliberately "
     "<b>retained</b> as genuine demand extremes, demonstrating that removal targets the corruption signature rather "
     "than large values indiscriminately. Small-count rows are statistically indistinguishable from genuine demand "
     "and negligible for MSE, so they were left untouched. After removal the x8 cluster disappears from the ratio "
     "spectrum (Figure 5).")
fig("fig08_removal_validation.png", "Figure 5. Ratio spectrum for high-count rows before (left) and after (right) "
    "removal. The secondary cluster near ratio=8 vanishes once the corrupted rows are removed.")

# ============================ 6. TUNING ============================
heading("6. Hyperparameter Optimization and Training-Time Matching")
para("On the cleaned data the chronological split gives 13,793 training and 3,449 test rows. Hyperparameters were "
     "selected on a validation carve-out (the last 12.5% of the training block, 1,724 rows) so that model selection "
     "respects the time ordering and never touches the test set. A grid search covered learning rate, depth, leaf "
     "size and L2 for the BDT, and width, L2 (alpha) and learning rate for the MLP.")
para("Matching training time required care: the BDT is roughly an order of magnitude more time-efficient than the "
     "MLP, so simply adding BDT iterations would overfit before reaching the MLP's cost. Instead the MLP was set to "
     "a near-optimal but moderately sized network, and the BDT was given a <b>small learning rate with many "
     "iterations</b> (keeping the statistical budget learning-rate x iterations near its optimum) with early "
     "stopping disabled, so that its iteration count controls wall-clock time. The iteration count was calibrated "
     "iteratively until the two full-training times agreed within ~6%.")
table([
    ["Hyperparameter", "BDT (final)", "MLP (final)"],
    ["Model / architecture", "HistGradientBoosting", "MLP, hidden (96, 64), ReLU"],
    ["Learning rate", "0.01072", "0.003 (init)"],
    ["Iterations / epochs", "3264 (early stop off)", "max 200 (early stop on; used 120)"],
    ["Depth / width", "max_depth=6", "two hidden layers 96, 64"],
    ["Regularization", "L2=1.0, min_samples_leaf=20", "alpha=0.001"],
    ["Batch / validation", "—", "batch=256, val_fraction=0.1, patience=15"],
    ["random_state", "42", "42"],
], [4.6 * cm, 6.3 * cm, 6.3 * cm])
para("Table 3. Final chosen hyperparameters (selected on the chronological validation split; training times matched).", CAP)

# ============================ 7. FINAL EVAL ============================
heading("7. Final Evaluation")
para("Both models were refit on the full training set with the final hyperparameters; training time was recorded "
     "and predictions were made on both the training and the held-out test set. Results are summarized in Table 4 "
     "and Figures 6-8.")
table([
    ["Metric", "BDT", "MLP"],
    ["Training time (s)", f"{B['train_time_s']:.2f}", f"{M['train_time_s']:.2f}"],
    ["MSE (train)", f"{B['mse_train']:.1f}", f"{M['mse_train']:.1f}"],
    ["MSE (test)", f"{B['mse_test']:.1f}", f"{M['mse_test']:.1f}"],
    ["RMSE (test)", f"{B['rmse_test']:.2f}", f"{M['rmse_test']:.2f}"],
    ["R² (train)", f"{B['r2_train']:.4f}", f"{M['r2_train']:.4f}"],
    ["R² (test)", f"{B['r2_test']:.4f}", f"{M['r2_test']:.4f}"],
    ["Train-to-test MSE gap", f"{B['mse_test']-B['mse_train']:.0f}", f"{M['mse_test']-M['mse_train']:.0f}"],
], [6.0 * cm, 5.6 * cm, 5.6 * cm])
para("Table 4. Final performance after outlier removal and tuning, with matched training time. Lower MSE / higher "
     "R2 is better; the test set is the later 20% of the timeline.", CAP)
fig("fig09_bdt_final_pred_vs_actual.png", "Figure 6. Final BDT predicted vs actual on train (left) and test (right) "
    "after cleaning and tuning. Points concentrate on the identity line with no corruption trail.")
fig("fig09_mlp_final_pred_vs_actual.png", "Figure 7. Final MLP predicted vs actual on train (left) and test (right). "
    "The training cloud is tighter than the test cloud, visible evidence of overfitting.")
fig("fig11_residual_analysis.png", "Figure 8. Test-set error analysis. Residual histograms (left) and residuals vs "
    "actual (right). The MLP carries a positive mean residual (+39.5) i.e. systematic over-prediction of the future "
    "period; the BDT mean residual is -25.0. Both have similar spread (~73).")

# ============================ 8. DISCUSSION ============================
heading("8. Discussion and Conclusion")
para(f"<b>Which regressor performs better?</b> On the held-out future test period the <b>BDT is better</b>: test "
     f"MSE {B['mse_test']:.0f} vs {M['mse_test']:.0f} for the MLP (RMSE {B['rmse_test']:.1f} vs {M['rmse_test']:.1f}; "
     f"R<super>2</super> {B['r2_test']:.3f} vs {M['r2_test']:.3f}), at essentially equal training cost "
     f"({B['train_time_s']:.2f} s vs {M['train_time_s']:.2f} s). Decomposing test MSE into bias<super>2</super> + "
     "variance, the MLP's larger error is driven mainly by a systematic positive bias (+39.5 counts) &mdash; it "
     "over-predicts the later period &mdash; whereas the BDT is closer to unbiased (-25.0).")
para(f"<b>Which shows stronger overfitting?</b> The <b>MLP</b>. It attains the lower training MSE "
     f"({M['mse_train']:.0f} vs {B['mse_train']:.0f}) and higher training R<super>2</super> "
     f"({M['r2_train']:.3f} vs {B['r2_train']:.3f}), yet its test error is worse, giving a larger train-to-test gap "
     f"({M['mse_test']-M['mse_train']:.0f} vs {B['mse_test']-B['mse_train']:.0f}). The MLP also looked better on the "
     "earlier validation carve-out but reversed on the later test block, indicating that it fits recent training "
     "patterns that do not transfer forward in time. The BDT's piecewise-constant, regularized structure is more "
     "robust to this temporal drift.")
para("<b>Key insight about the data.</b> The decisive step was not model choice but the predicted-vs-actual "
     "diagnosis: a factor-8 corruption of a small fraction of targets dominated the raw MSE (Table 2) and would "
     "have masked any genuine model comparison. The divisibility-by-8 signature, validated against the natural "
     "1/8 rate, made the removal principled rather than arbitrary. After cleaning, both models reach R<super>2</super> "
     "above 0.85 on the future period, confirming that hour-of-day, calendar and weather features explain most of "
     "the demand variation.")
para("<b>Limitations.</b> Training times are wall-clock measurements on a single machine and vary with system load; "
     "the match is approximate (~6%). The chronological split intentionally stresses temporal generalization, so "
     "absolute errors are larger than a random split would give. A handful of genuine extreme-demand hours remain "
     "hard to fit for both models.")

# ============================ 9. REPRODUCIBILITY ============================
heading("9. Reproducibility")
para("Python 3.11; pandas, scikit-learn 1.9, matplotlib. All stochastic models use random_state=42. Preprocessing "
     "(one-hot + standardization) is fit on training data only; the split is chronological (shuffle=False). The "
     "analysis scripts (01_eda.py, 02_diagnose.py, 03_baseline.py, 04b_detector.py, 05_tune.py, 05b_match.py, "
     "06_final.py, 06b_extra_figs.py) and intermediate JSON/CSV artifacts are kept in the FinalProject_work folder.", SMALL)

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Project - BDT vs MLP Bike Rental Regression",
                        author="Data Analysis Final Project")
doc.build(story)
print("PDF written:", OUT, "size", OUT.stat().st_size)