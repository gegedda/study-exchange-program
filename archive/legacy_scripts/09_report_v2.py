# -*- coding: utf-8 -*-
"""Polished v2 report: conclusion-first, publication-style tables/figures.
All English. Numbers read from saved JSON; no analysis is changed.
"""
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

BASE = Path(r"C:\Users\DELL\Desktop\交换课程项目")
WORK = BASE / "FinalProject_work"
FIG = WORK / "figures_v2"
OUT = BASE / "FinalProject_Report_Polished.pdf"

base = json.loads((WORK / "baseline_results.json").read_text(encoding="utf-8"))
det = json.loads((WORK / "detector_results.json").read_text(encoding="utf-8"))
fin = json.loads((WORK / "final_results.json").read_text(encoding="utf-8"))
B, M = fin["models"]["BDT"], fin["models"]["MLP"]
gap_b = B["mse_test"] - B["mse_train"]
gap_m = M["mse_test"] - M["mse_train"]

# ---------- theme ----------
PRIMARY = colors.HexColor("#0072B2")
DARK = colors.HexColor("#16324A")
VERM = colors.HexColor("#D55E00")
GREEN = colors.HexColor("#009E73")
LIGHT = colors.HexColor("#F2F7FB")
WINBG = colors.HexColor("#E6F4EC")
CARDBG = colors.HexColor("#F5F8FB")
BORDER = colors.HexColor("#C9D6E2")
MUTED = colors.HexColor("#5A6B7B")

ss = getSampleStyleSheet()
TITLE = ParagraphStyle("TITLE", parent=ss["Title"], fontSize=19, leading=23, spaceAfter=4, textColor=DARK)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=10.5, leading=14.5, textColor=MUTED, alignment=1)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=13, leading=16, spaceBefore=11, spaceAfter=2, textColor=DARK)
BODY = ParagraphStyle("BODY", parent=ss["BodyText"], fontSize=9.7, leading=14.2, spaceAfter=6, alignment=4, textColor=colors.HexColor("#1F2A33"))
CAP = ParagraphStyle("CAP", parent=ss["Normal"], fontSize=8.4, leading=11.2, textColor=MUTED, alignment=1, spaceBefore=3, spaceAfter=9)
SMALL = ParagraphStyle("SMALL", parent=ss["Normal"], fontSize=8.2, leading=11, textColor=MUTED)
CELL = ParagraphStyle("CELL", parent=ss["Normal"], fontSize=8.7, leading=11.4, textColor=colors.HexColor("#1F2A33"))
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
CELLC = ParagraphStyle("CELLC", parent=CELL, alignment=1)
CELLCB = ParagraphStyle("CELLCB", parent=CELLB, alignment=1)
HEAD = ParagraphStyle("HEAD", parent=CELLB, textColor=colors.white, alignment=1, fontSize=8.8)
HEADL = ParagraphStyle("HEADL", parent=HEAD, alignment=0)
KPI_NUM = ParagraphStyle("KPI_NUM", parent=ss["Normal"], fontSize=15.5, leading=18, alignment=1, fontName="Helvetica-Bold")
KPI_LAB = ParagraphStyle("KPI_LAB", parent=ss["Normal"], fontSize=7.7, leading=10, alignment=1, textColor=MUTED)
BLUF = ParagraphStyle("BLUF", parent=BODY, fontSize=9.8, leading=14.4, spaceAfter=0)

story = []

def P(t, s=BODY):
    return Paragraph(t, s)

def h1(num, text):
    story.append(Paragraph(f"{num}.&nbsp;&nbsp;{text}", H1))
    story.append(HRFlowable(width="100%", thickness=0.9, color=PRIMARY, spaceBefore=2, spaceAfter=7))

def figure(name, caption, max_w=17.0 * cm, max_h=13.0 * cm):
    p = FIG / name
    iw, ih = PILImage.open(p).size
    sc = min(max_w / iw, max_h / ih)
    img = Image(str(p), width=iw * sc, height=ih * sc)
    story.append(KeepTogether([img, Spacer(1, 2), Paragraph(caption, CAP)]))

def table(rows, widths, highlights=None, header_bg=DARK, font_size=8.7):
    """rows: list of lists of strings (row 0 = header). highlights: {(r,c): color}."""
    data = []
    for r, row in enumerate(rows):
        line = []
        for c, val in enumerate(row):
            if r == 0:
                line.append(P(str(val), HEADL if c == 0 else HEAD))
            else:
                style = CELLB if (c == 0) else CELLC
                line.append(P(str(val), style))
        data.append(line)
    t = Table(data, colWidths=widths, repeatRows=1)
    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
    ]
    for (r, c), col in (highlights or {}).items():
        cmds.append(("BACKGROUND", (c, r), (c, r), col))
    t.setStyle(TableStyle(cmds))
    story.append(t)
    story.append(Spacer(1, 4))

def caption(text):
    story.append(Paragraph(text, CAP))

# ============================ HEADER ============================
story.append(P("Bike-Rental Demand Regression: BDT vs MLP", TITLE))
story.append(P("Comparing a Histogram-Boosted Decision Tree and a Multilayer Perceptron for Hourly Rental Prediction", SUB))
story.append(P("Introduction to Data Analysis and Machine Learning with Python &nbsp;|&nbsp; Final Project &nbsp;|&nbsp; December 2026", SUB))
story.append(Spacer(1, 12))

# KPI cards
def kpi(value, label, bar):
    inner = [P(value, KPI_NUM), Spacer(1, 2), P(label, KPI_LAB)]
    return inner

cards = [
    ("5,920", "Best test MSE - BDT", "#0072B2", PRIMARY),
    ("0.878", "Best test R<super>2</super> - BDT", "#0072B2", PRIMARY),
    ("7.41 s / 7.90 s", "Matched train time (BDT / MLP)", "#009E73", GREEN),
    ("137 (0.79%)", "Rows removed after diagnosis", "#D55E00", VERM),
]
card_cells = []
bar_cmds = []
for i, (v, l, hexc, col) in enumerate(cards):
    card_cells.append([P(f'<font color="{hexc}">{v}</font>', KPI_NUM),
                       Spacer(1, 2), P(l, KPI_LAB)])
    bar_cmds.append(("LINEABOVE", (i, 0), (i, 0), 2.4, col))
kpi_tbl = Table([[c for c in card_cells]], colWidths=[4.25 * cm] * 4)
kpi_style = [
    ("BACKGROUND", (0, 0), (-1, -1), CARDBG),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 8),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.white),
] + bar_cmds
kpi_tbl.setStyle(TableStyle(kpi_style))
story.append(kpi_tbl)
story.append(Spacer(1, 9))

bluf = Table([[P("<b>Bottom line.</b> A factor-8 corruption of a small subset of targets dominated the raw error; "
                 "after removing 137 problematic rows, the <b>boosted decision tree (BDT) generalizes best</b> to the "
                 "held-out future period (test MSE 5,920; R<super>2</super> 0.878) at matched training time "
                 "(7.41 s vs 7.90 s). The MLP fits the training data more tightly (train MSE 805) but transfers worse "
                 "(test MSE 6,939) and shows the larger overfitting gap (6,133 vs 4,752).", BLUF)]],
             colWidths=[17.2 * cm])
bluf.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EAF3FA")),
    ("LINEBEFORE", (0, 0), (0, -1), 3, PRIMARY),
    ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
]))
story.append(bluf)
story.append(Spacer(1, 6))

# ============================ 1 ============================
h1(1, "Objective and Analytical Plan")
story.append(P(
    "The task is to predict the hourly rental count <i>cnt</i> from calendar and weather features and to compare a "
    "histogram-based gradient-boosted tree (<i>HistGradientBoostingRegressor</i>, BDT) with a neural network "
    "(<i>MLPRegressor</i>, MLP) on accuracy, training cost and generalization. The analysis follows one diagnostic "
    "chain: <b>audit the data -&gt; inspect distributions -&gt; fit baselines and read predicted-vs-actual plots -&gt; "
    "remove principled outliers -&gt; tune and match training time -&gt; evaluate on train and future test sets.</b>"))

# ============================ 2 ============================
h1(2, "Data Audit")
story.append(P(
    "The file contains <b>17,379 rows and 13 columns</b>: eight categorical codes "
    "(season, yr, mnth, hr, holiday, weekday, workingday, weathersit), four normalized continuous weather variables "
    "(temp, atemp, hum, windspeed) and the target cnt. The identifier/date columns named in the hand-out are absent, "
    "so none is used as a predictor. There are <b>no missing values</b>, all category codes are valid, and all "
    "continuous values lie in [0,1]. A calendar reconstructed from the hour wrap and weekday advance spans "
    "<b>731 days (2011-01-01 to 2012-12-31)</b> and is internally consistent; missing hours around Hurricane Sandy "
    "(late Oct 2012) and a zero-humidity fault day (2011-03-10) are retained as recording properties rather than "
    "silently imputed. Two exact duplicate rows were removed (keep-first); ten groups of identical features about a "
    "week apart with different counts were retained as legitimate repeated conditions."))
table([
    ["Check", "Result"],
    ["Shape", "17,379 rows x 13 columns"],
    ["Missing values / code ranges", "0 missing; all categorical and [0,1] ranges valid"],
    ["Exact duplicates", "2 removed (second occurrence at rows 8126, 13727)"],
    ["Calendar", "731 days; weekday / month / year / holiday / working-day consistent"],
    ["Raw target range", "1 to 6,712; clean bulk ceiling about 977"],
], [5.4 * cm, 11.8 * cm])
caption("Table 1. Data integrity summary.")

# ============================ 3 ============================
h1(3, "Exploratory Structure")
story.append(P(
    "All twelve predictors and the target were plotted (Figure 1). Demand is organized primarily by hour and working "
    "schedule: working days show sharp commuting peaks near 8 h and 17-18 h, whereas non-working days show a broader "
    "midday hump (Figure 2). The hour-by-weekday heatmap makes this schedule structure explicit. Demand also grows "
    "from 2011 to 2012 and falls under adverse weather. The raw target distribution has a sparse tail to 6,712 "
    "detached from the main body, the first indication of corrupted targets."))
figure("fig1_overview.png",
       "<b>Figure 1.</b> Distributions of all 12 predictors and the target (raw data). The target (orange) has an "
       "extreme tail disconnected from the bulk.")
figure("fig2_rhythms.png",
       "<b>Figure 2.</b> Demand rhythms after cleaning. (a) Median hourly profile with inter-quartile band: bimodal "
       "commuting pattern on working days vs a single leisure peak otherwise. (b) Hour x weekday median-demand heatmap.")

# ============================ 4 ============================
h1(4, "Baseline Diagnosis and Outlier Removal")
story.append(P(
    "Preprocessing follows the starter notebook: one-hot encoding of the eight categorical features and "
    "standardization of the four continuous features, with encoder/scaler fit on the training portion only. The "
    "chronological 80/20 split (shuffle=False) gives 13,903 train / 3,476 test rows and 61 processed features on the "
    "raw data. Starter hyperparameters produced the baseline below; both errors are dominated by a few gross targets."))
table([
    ["Baseline model", "Train time (s)", "MSE train", "MSE test"],
    ["BDT (lr=0.02, depth=4, 100 iter)", f"{base['BDT']['fit_time_s']:.3f}",
     f"{base['BDT']['mse_train']:,.0f}", f"{base['BDT']['mse_test']:,.0f}"],
    ["MLP ((8,8), 20 epochs)", f"{base['MLP']['fit_time_s']:.3f}",
     f"{base['MLP']['mse_train']:,.0f}", f"{base['MLP']['mse_test']:,.0f}"],
], [7.4 * cm, 3.3 * cm, 3.25 * cm, 3.25 * cm])
caption("Table 2. Baseline performance on the raw, uncleaned data.")
story.append(P(
    "The baseline predicted-vs-actual plot (Figure 3a) reveals the decisive anomaly: beyond the identity-line cloud "
    "there is a horizontal trail of small predictions with actual values up to 6,712, following "
    "<b>actual ~ 8 x predicted</b>. All 94 rows with cnt &gt; 977 are divisible by 8, and dividing by 8 "
    "returns ordinary counts (123-839); the chance of 94 independent counts all being multiples of 8 is "
    "(1/8)<super>94</super>. To detect inflated values hidden below the ceiling, a robust BDT was fit after removing "
    "those 94 rows and actual/prediction ratios were examined. In the high-count, high-residual region "
    "(cnt &gt;= 120 and ratio &gt; 3.5), 41 of 43 rows (95.3%) are divisible by 8 versus a natural rate of 13.1% "
    "(Figure 3b). A row was therefore flagged only when it was divisible by 8, had cnt &gt;= 120 and ratio &gt; 3.5, "
    "and cnt/8 fell within a plausible band around the robust prediction."))
story.append(P(
    f"This yields <b>{det['n_removed_total_cnt']} corrupted rows</b> (94 obvious + "
    f"{det['n_hidden_flagged']} hidden), plus the 2 exact duplicates: <b>137 rows (0.79%) removed</b>, leaving "
    f"{fin['n_clean']:,} rows (Figure 3c). Two genuine high-demand hours that are not divisible by 8 (cnt = 597 and "
    "283) were deliberately retained, showing the rule targets the corruption signature rather than large values. "
    "Low-count night hours were excluded because ratios explode when predictions are near zero."))
figure("fig3_anomaly.png",
       "<b>Figure 3.</b> Evidence chain for cleaning. (a) Baseline BDT predicted vs actual: flagged rows lie on the "
       "y = x/8 trail. (b) Divisibility-by-8 enrichment in the high-residual region vs the high-count bulk. "
       "(c) Composition of the 137 removed rows.")

# ============================ 5 ============================
h1(5, "Tuning and Training-Time Matching")
story.append(P(
    "On cleaned data the chronological split is 13,793 train / 3,449 test rows. Hyperparameters were selected on the "
    "last 12.5% of the training block (1,724 rows) as a time-ordered validation set; the final test block was never "
    "used for selection. Grids covered learning rate, depth, leaf size and L2 for the BDT, and width, L2 and learning "
    "rate for the MLP."))
story.append(P(
    "<b>Matching wall-clock time required an explicit choice.</b> HistGradientBoosting enables early stopping "
    "automatically above 10,000 rows and is intrinsically about an order of magnitude faster, so adding iterations "
    "does not linearly increase its runtime and simply chasing the MLP clock would overfit. The MLP was set to a "
    "near-optimal medium network; the BDT used a small learning rate with many iterations (keeping the statistical "
    "budget lr x iterations near its optimum) with early stopping disabled, and its iteration count was calibrated "
    "until full-training times agreed within about 6%."))
table([
    ["Hyperparameter", "BDT (final)", "MLP (final)"],
    ["Model", "HistGradientBoostingRegressor", "MLPRegressor, hidden (96, 64), ReLU"],
    ["Learning rate", "0.01072", "0.003 (initial)"],
    ["Iterations / epochs", "3,264; early stopping off", "max 200; early stopping on; stopped at 120"],
    ["Capacity", "max_depth 6, min_samples_leaf 20", "two hidden layers of 96 and 64 units"],
    ["Regularization", "L2 = 1.0", "alpha = 0.001"],
    ["Batching / validation", "-", "batch 256; validation_fraction 0.1; patience 15"],
    ["Random seed", "42", "42"],
], [4.3 * cm, 6.45 * cm, 6.45 * cm])
caption("Table 3. Final hyperparameters selected on the chronological validation split, with matched training cost.")

# ============================ 6 ============================
h1(6, "Final Evaluation")
hl = {
    (3, 1): WINBG, (4, 1): WINBG, (6, 1): WINBG, (7, 1): WINBG,  # BDT test MSE/RMSE/test R2/gap
}
table([
    ["Metric", "BDT", "MLP"],
    ["Training time (s)", f"{B['train_time_s']:.2f}", f"{M['train_time_s']:.2f}"],
    ["MSE - train", f"{B['mse_train']:,.1f}", f"<b>{M['mse_train']:,.1f}</b> (lower)"],
    ["MSE - test", f"<b>{B['mse_test']:,.1f}</b>", f"{M['mse_test']:,.1f}"],
    ["RMSE - test", f"<b>{B['rmse_test']:.2f}</b>", f"{M['rmse_test']:.2f}"],
    ["R<super>2</super> - train", f"{B['r2_train']:.4f}", f"<b>{M['r2_train']:.4f}</b>"],
    ["R<super>2</super> - test", f"<b>{B['r2_test']:.4f}</b>", f"{M['r2_test']:.4f}"],
    ["Train-to-test MSE gap", f"<b>{gap_b:,.0f}</b>", f"{gap_m:,.0f}"],
], [6.2 * cm, 5.5 * cm, 5.5 * cm], highlights=hl)
caption("Table 4. Final results on cleaned data with matched training time. Green cells mark the better value on "
        "the unseen future test period; the MLP's lower training error alongside its larger test gap indicates overfitting.")
figure("fig4_final_scatter.png",
       "<b>Figure 4.</b> Final predicted vs actual, shared 0-1,020 axes. (a,b) BDT train/test; (c,d) MLP train/test. "
       "The corruption trail is gone; the MLP's tighter training cloud but more dispersed test cloud visualizes its "
       "larger generalization gap.")
figure("fig5_errors.png",
       "<b>Figure 5.</b> Test error analysis. (a) Residual distributions: BDT mean -25.0 (sd 73), MLP mean +39.5 "
       "(sd 73); the MLP systematically over-predicts the later period. (b) Train vs test MSE with the generalization "
       "gap annotated.")

# ============================ 7 ============================
story.append(PageBreak())
h1(7, "Discussion and Conclusion")
story.append(P(
    f"<b>Which regressor performs better?</b> On the held-out future test period the <b>BDT wins</b>: test MSE "
    f"{B['mse_test']:,.0f} vs {M['mse_test']:,.0f} (RMSE {B['rmse_test']:.1f} vs {M['rmse_test']:.1f}; "
    f"R<super>2</super> {B['r2_test']:.3f} vs {M['r2_test']:.3f}) at essentially equal cost "
    f"({B['train_time_s']:.2f} s vs {M['train_time_s']:.2f} s). The MLP's excess error is largely systematic: its "
    "positive mean residual (+39.5 counts) indicates over-prediction under temporal drift, whereas the BDT is closer "
    "to unbiased (-25.0); both have similar residual spread (about 73)."))
story.append(P(
    f"<b>Which model overfits more strongly?</b> The <b>MLP</b>. It reaches the lower training MSE "
    f"({M['mse_train']:,.0f} vs {B['mse_train']:,.0f}) and higher training R<super>2</super> "
    f"({M['r2_train']:.3f} vs {B['r2_train']:.3f}), yet the worse test MSE, giving the larger train-to-test gap "
    f"({gap_m:,.0f} vs {gap_b:,.0f}). It also led on the earlier chronological validation block but reversed on the "
    "latest 20% test block, consistent with fitting recent patterns that do not carry forward; the regularized, "
    "piecewise-constant BDT is more robust to this drift."))
story.append(P(
    "<b>Key insight.</b> The decisive step was data diagnosis rather than model choice: a small factor-8 corruption "
    "dominated raw MSE and would have obscured any fair comparison, and the divisibility signature made removal "
    "quantitative instead of arbitrary. After cleaning, both models explain over 85% of future-period variance."))
story.append(P(
    "<b>Limitations.</b> Wall-clock times are machine-load dependent and matched only to about 6%; the chronological "
    "split deliberately stresses forward generalization and therefore yields larger errors than a random split; a "
    "few genuine extreme-demand hours remain difficult for both models."))
story.append(Spacer(1, 4))
story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=5))
story.append(P(
    "<b>Reproducibility.</b> Python 3.11 with pandas, scikit-learn 1.9 and matplotlib; random_state=42 throughout; "
    "preprocessing fit on training data only; chronological split (shuffle=False). Scripts 01-09 and all JSON/CSV "
    "artifacts are retained in the FinalProject_work folder.", SMALL))

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.1 * cm,
                      "Introduction to Data Analysis and Machine Learning with Python - Final Project")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, str(doc.page))
    canvas.setStrokeColor(BORDER)
    canvas.line(2 * cm, 1.35 * cm, A4[0] - 2 * cm, 1.35 * cm)
    canvas.restoreState()

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm,
                        topMargin=1.7 * cm, bottomMargin=1.8 * cm,
                        title="Final Project Report (Polished) - BDT vs MLP Bike Rental Regression",
                        author="Data Analysis Final Project")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written:", OUT, "size", OUT.stat().st_size)
