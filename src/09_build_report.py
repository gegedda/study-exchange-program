# -*- coding: utf-8 -*-
"""v3 report: Times New Roman, pure black text with bold emphasis, three-line tables,
cool-palette figures with declarative captions, abstract first, page number only in footer.
Numbers come from the saved analysis JSON; analysis itself is unchanged.
"""
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak,
                                Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from project_paths import FIGURES as FIG, METRICS, REPORT_PDF as OUT

# ---------- Times New Roman ----------
FD = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("TNR", str(FD / "times.ttf")))
pdfmetrics.registerFont(TTFont("TNR-Bold", str(FD / "timesbd.ttf")))
pdfmetrics.registerFont(TTFont("TNR-Italic", str(FD / "timesi.ttf")))
pdfmetrics.registerFont(TTFont("TNR-BoldItalic", str(FD / "timesbi.ttf")))
registerFontFamily("TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic", boldItalic="TNR-BoldItalic")
# Courier New is used only for the verbatim code listings in the appendix.
pdfmetrics.registerFont(TTFont("Mono", str(FD / "cour.ttf")))
pdfmetrics.registerFont(TTFont("Mono-Bold", str(FD / "courbd.ttf")))

base = json.loads((METRICS / "baseline_results.json").read_text(encoding="utf-8"))
det = json.loads((METRICS / "detector_results.json").read_text(encoding="utf-8"))
fin = json.loads((METRICS / "final_results.json").read_text(encoding="utf-8"))
B, M = fin["models"]["BDT"], fin["models"]["MLP"]
gap_b = B["mse_test"] - B["mse_train"]
gap_m = M["mse_test"] - M["mse_train"]

# ---------- theme: black text, cool accents ----------
BLACK = colors.HexColor("#000000")
NAVY = colors.HexColor("#1B3A5C")
BLUE = colors.HexColor("#0072B2")
WHITE = colors.white

TITLE = ParagraphStyle("TITLE", fontName="TNR-Bold", fontSize=18.5, leading=22.5,
                       textColor=BLACK, alignment=1, spaceAfter=6)
SUBTITLE = ParagraphStyle("SUBTITLE", fontName="TNR", fontSize=12, leading=15.5,
                          textColor=BLACK, alignment=1)
META = ParagraphStyle("META", fontName="TNR", fontSize=10.5, leading=14,
                      textColor=BLACK, alignment=1)
ABST = ParagraphStyle("ABST", fontName="TNR", fontSize=10.3, leading=14.6,
                      textColor=BLACK, alignment=4, spaceAfter=6)
H1 = ParagraphStyle("H1", fontName="TNR-Bold", fontSize=13.2, leading=16.5,
                    textColor=BLACK, spaceBefore=11, spaceAfter=2, keepWithNext=1)
BODY = ParagraphStyle("BODY", fontName="TNR", fontSize=10.3, leading=14.4,
                      textColor=BLACK, alignment=4, spaceAfter=6)
CAP = ParagraphStyle("CAP", fontName="TNR", fontSize=9.4, leading=12.4,
                     textColor=BLACK, alignment=TA_LEFT, spaceBefore=3, spaceAfter=10)
TCAP = ParagraphStyle("TCAP", fontName="TNR", fontSize=9.4, leading=12.4,
                      textColor=BLACK, alignment=TA_LEFT, spaceAfter=3)
SMALL = ParagraphStyle("SMALL", fontName="TNR", fontSize=9.2, leading=12.2,
                       textColor=BLACK, alignment=4)
CELL = ParagraphStyle("CELL", fontName="TNR", fontSize=9.4, leading=11.8, textColor=BLACK)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="TNR-Bold")
CELLC = ParagraphStyle("CELLC", parent=CELL, alignment=1)
HEAD = ParagraphStyle("HEAD", parent=CELLB, alignment=1)
HEADL = ParagraphStyle("HEADL", parent=HEAD, alignment=0)
AH1 = ParagraphStyle("AH1", parent=H1, spaceBefore=0)
H2 = ParagraphStyle("H2", fontName="TNR-Bold", fontSize=10.8, leading=13.5,
                    textColor=BLACK, spaceBefore=8, spaceAfter=3, keepWithNext=1)
CODE = ParagraphStyle("CODE", fontName="Mono", fontSize=7.4, leading=9.5,
                      textColor=BLACK)
CODECAP = ParagraphStyle("CODECAP", fontName="TNR", fontSize=8.9, leading=11.4,
                         textColor=BLACK, spaceBefore=3, spaceAfter=4, keepWithNext=1)

story = []

def P(t, s=BODY):
    return Paragraph(t, s)

def h1(num, text, first=None):
    """Section heading + rule; optionally bound with its first block to avoid orphan headings."""
    head = [Paragraph(f"{num}.&nbsp;&nbsp;{text}", H1),
            HRFlowable(width="100%", thickness=0.8, color=NAVY, spaceBefore=2, spaceAfter=7)]
    if isinstance(first, str):
        story.append(KeepTogether(head + [Paragraph(first, BODY)]))
    elif isinstance(first, list):
        story.append(KeepTogether(head + first))
    else:
        story.extend(head)

def figure(name, caption, max_w=17.0 * cm, max_h=12.6 * cm):
    p = FIG / name
    iw, ih = PILImage.open(p).size
    sc = min(max_w / iw, max_h / ih)
    img = Image(str(p), width=iw * sc, height=ih * sc)
    story.append(KeepTogether([img, Spacer(1, 2), Paragraph(caption, CAP)]))

def three_line(rows, widths, bold=()):
    """Booktabs-style three-line table. bold = set of (row, col) body cells to bold."""
    data = []
    for r, row in enumerate(rows):
        line = []
        for c, val in enumerate(row):
            if r == 0:
                line.append(P(str(val), HEADL if c == 0 else HEAD))
            else:
                if c == 0:
                    line.append(P(f"<b>{val}</b>", CELL))
                else:
                    txt = f"<b>{val}</b>" if (r, c) in bold else str(val)
                    line.append(P(txt, CELLC))
        data.append(line)
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEABOVE", (0, 0), (-1, 0), 1.4, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 1.4, BLACK),
    ]))
    return t

def table_flow(rows, widths, caption, bold=()):
    return [Paragraph(caption, TCAP), three_line(rows, widths, bold)]

def table_block(rows, widths, caption, bold=()):
    story.append(KeepTogether(table_flow(rows, widths, caption, bold)))
    story.append(Spacer(1, 10))

def appendix_heading(text):
    story.append(Paragraph(text, AH1))
    story.append(HRFlowable(width="100%", thickness=0.8, color=NAVY, spaceBefore=2, spaceAfter=7))

def code_block(code, caption, heading=None):
    """Pure-black Courier New code listing in a cool-tinted box with a navy left rule."""
    code = code.strip("\n")
    longest = max(len(line) for line in code.split("\n"))
    assert longest <= 102, f"appendix code line too long ({longest} chars)"
    box = Table([[Preformatted(code, CODE)]], colWidths=[17.0 * cm], hAlign="LEFT")
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F7FA")),
        ("LINEBEFORE", (0, 0), (0, -1), 1.8, NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    parts = []
    if heading:
        parts.append(Paragraph(heading, H2))
    parts.extend([Paragraph(caption, CODECAP), box])
    story.append(KeepTogether(parts))
    story.append(Spacer(1, 8))

# ============================ HEADER + ABSTRACT ============================
story.append(P("A Boosted Decision Tree Generalizes Better Than an MLP<br/>for Hourly Bike-Rental Demand Prediction", TITLE))
story.append(Spacer(1, 2))
story.append(P("Introduction to Data Analysis and Machine Learning with Python", SUBTITLE))
story.append(P("Final Exam &nbsp;|&nbsp; December 2026", META))
story.append(Spacer(1, 10))
story.append(HRFlowable(width="100%", thickness=1.0, color=NAVY, spaceAfter=9))

story.append(P(
    "<b>Abstract.</b> A histogram-based gradient-boosted decision tree (BDT) and a multilayer perceptron (MLP) "
    "were compared on hourly bike-rental demand. The raw data were complete and internally consistent, but the "
    "predicted-versus-actual diagnostics revealed a planted factor-8 corruption of a small subset of target values. "
    "The corruption signature&mdash;95.3% of high-residual candidates divisible by 8 against a 13.1% natural "
    "rate&mdash;identified 135 corrupted rows plus 2 exact duplicates, 137 of 17,379 rows (0.79%), which were "
    "removed. With hyperparameters tuned on a chronological validation split and training time matched "
    f"({B['train_time_s']:.2f} s vs {M['train_time_s']:.2f} s), the BDT predicted the held-out future period better "
    f"(test MSE {B['mse_test']:,.0f} vs {M['mse_test']:,.0f}; R<super>2</super> {B['r2_test']:.3f} vs "
    f"{M['r2_test']:.3f}), whereas the MLP fitted the training data more tightly (MSE {M['mse_train']:,.0f} vs "
    f"{B['mse_train']:,.0f}) and had the larger overfitting gap ({gap_m:,.0f} vs {gap_b:,.0f}). Data diagnosis, "
    "not model choice, was the decisive step.", ABST))
story.append(Spacer(1, 4))

# ============================ 1 ============================
h1(1, "Objective and Analytical Plan",
   "The task is to predict the hourly rental count <i>cnt</i> from calendar and weather features and to compare a "
   "histogram-based gradient-boosted tree (<i>HistGradientBoostingRegressor</i>, BDT) with a neural network "
   "(<i>MLPRegressor</i>, MLP) on accuracy, training cost and generalization. The analysis follows one diagnostic "
   "chain: <b>audit the data &rarr; inspect distributions &rarr; fit baselines and read predicted-vs-actual plots "
   "&rarr; remove principled outliers &rarr; tune and match training time &rarr; evaluate on train and future test "
   "sets.</b>")

# ============================ 2 ============================
h1(2, "Data Audit",
   "The file contains <b>17,379 rows and 13 columns</b>: eight categorical codes (season, yr, mnth, hr, holiday, "
    "weekday, workingday, weathersit), four normalized continuous weather variables (temp, atemp, hum, windspeed) "
    "and the target cnt. The identifier/date columns named in the hand-out are absent, so none is used as a "
    "predictor. There are <b>no missing values</b>, all category codes are valid, and all continuous values lie in "
    "[0,1]. A calendar reconstructed from the hour wrap and weekday advance spans <b>731 days (2011-01-01 to "
    "2012-12-31)</b> and is internally consistent; missing hours around Hurricane Sandy (late Oct 2012) and a "
    "zero-humidity fault day (2011-03-10) are retained as recording properties rather than silently imputed. Two "
    "exact duplicate rows were removed (keep-first); ten groups of identical features about a week apart with "
    "different counts were retained as legitimate repeated conditions.")
table_block([
    ["Check", "Result"],
    ["Shape", "17,379 rows \u00d7 13 columns"],
    ["Missing values / code ranges", "0 missing; all categorical and [0,1] ranges valid"],
    ["Exact duplicates", "2 removed (second occurrence at rows 8126, 13727)"],
    ["Calendar", "731 days; weekday / month / year / holiday / working-day consistent"],
    ["Raw target range", "1 to 6,712; clean bulk ceiling about 977"],
], [5.4 * cm, 11.8 * cm],
    "<b>Table 1. The raw file is complete and internally consistent, but the target carries an extreme tail.</b> "
    "Checks cover shape, missing values, duplicate rows, calendar coherence and the raw target range "
    "(cnt = 1\u20136,712; clean bulk ceiling near 977).")

# ============================ 3 ============================
h1(3, "Exploratory Structure",
   "All twelve predictors and the target were plotted (Figure 1). Demand is organized primarily by hour and "
   "working schedule: working days show sharp commuting peaks near 8 h and 17\u201318 h, whereas non-working days "
   "show a broader midday hump (Figure 2). The hour-by-weekday heatmap makes this schedule structure explicit. "
   "Demand also grows from 2011 to 2012 and falls under adverse weather. The raw target distribution has a sparse "
   "tail to 6,712 detached from the main body, the first indication of corrupted targets.")
figure("fig1_overview.png",
       "<b>Figure 1. All twelve predictors are well-behaved; only the target has a detached extreme tail.</b> "
       "Distributions of every feature and of cnt on the raw data. Categorical variables take only valid codes, the "
       "continuous variables fill [0,1], and the target (dark blue) extends to 6,712 although the bulk ends near 977.",
       max_w=15.5 * cm, max_h=11.4 * cm)
figure("fig2_rhythms.png",
       "<b>Figure 2. Demand follows a working-day commuting rhythm and a leisure rhythm on other days.</b> "
       "(a) Median hourly profile with interquartile band; working days peak near 8 h and 17\u201318 h, while "
       "non-working days show a single midday hump. (b) Median demand by hour and weekday; the morning and evening "
       "rush hours dominate Monday to Friday.", max_w=16.5 * cm, max_h=7.0 * cm)

# ============================ 4 ============================
h1(4, "Baseline Diagnosis and Outlier Removal",
   "Preprocessing follows the starter notebook: one-hot encoding of the eight categorical features and "
   "standardization of the four continuous features, with encoder/scaler fit on the training portion only. The "
   "chronological 80/20 split (shuffle = False) gives 13,903 train / 3,476 test rows and 61 processed features on "
   "the raw data. Starter hyperparameters produced the baseline below; both errors are dominated by a few gross "
   "targets.")
table_block([
    ["Baseline model", "Train time (s)", "MSE train", "MSE test"],
    ["BDT (lr = 0.02, depth = 4, 100 iter)", f"{base['BDT']['fit_time_s']:.3f}",
     f"{base['BDT']['mse_train']:,.0f}", f"{base['BDT']['mse_test']:,.0f}"],
    ["MLP ((8, 8), 20 epochs)", f"{base['MLP']['fit_time_s']:.3f}",
     f"{base['MLP']['mse_train']:,.0f}", f"{base['MLP']['mse_test']:,.0f}"],
], [7.4 * cm, 3.3 * cm, 3.25 * cm, 3.25 * cm],
    "<b>Table 2. Baseline errors on the raw data are two orders of magnitude above the clean-data errors.</b> "
    "Starter hyperparameters on the raw chronological 80/20 split; MSE is in (rentals per hour)<super>2</super>. "
    "The gross targets, not the models, dominate both columns.")
story.append(P(
    "The baseline predicted-vs-actual plot (Figure 3a) reveals the decisive anomaly: beyond the identity-line cloud "
    "there is a horizontal trail of small predictions with actual values up to 6,712, following "
    "<b>actual &asymp; 8 \u00d7 predicted</b>. All 94 rows with cnt &gt; 977 are divisible by 8, and dividing by 8 "
    "returns ordinary counts (123\u2013839); the chance of 94 independent counts all being multiples of 8 is "
    "(1/8)<super>94</super>. To detect inflated values hidden below the ceiling, a robust BDT was fit after removing "
    "those 94 rows and actual/prediction ratios were examined. In the high-count, high-residual region "
    "(cnt &ge; 120 and ratio &gt; 3.5), 41 of 43 rows (95.3%) are divisible by 8 versus a natural rate of 13.1% "
    "(Figure 3b). A row was therefore flagged only when it was divisible by 8, had cnt &ge; 120 and ratio &gt; 3.5, "
    "and cnt/8 fell within a plausible band around the robust prediction."))
story.append(P(
    f"This yields <b>{det['n_removed_total_cnt']} corrupted rows</b> (94 obvious + "
    f"{det['n_hidden_flagged']} hidden), plus the 2 exact duplicates: <b>137 rows (0.79%) removed</b>, leaving "
    f"{fin['n_clean']:,} rows (Figure 3c). Two genuine high-demand hours that are not divisible by 8 (cnt = 597 and "
    "283) were deliberately retained, showing the rule targets the corruption signature rather than large values. "
    "Low-count night hours were excluded because ratios explode when predictions are near zero."))
figure("fig3_anomaly.png",
       "<b>Figure 3. Three independent views identify a factor-8 corruption and justify the removal of 137 rows.</b> "
       "(a) Baseline BDT predicted versus actual; flagged rows lie on the y = x/8 trail. (b) Among high-count, "
       "high-residual candidates, 95.3% are divisible by 8 versus 13.1% in the high-count bulk. (c) The 137 removed "
       "rows: 94 obvious inflated values, 41 hidden inflated values, and 2 exact duplicates.",
       max_w=16.5 * cm, max_h=8.5 * cm)

# ============================ 5 ============================
h1(5, "Tuning and Training-Time Matching",
   "On cleaned data the chronological split is 13,793 train / 3,449 test rows. Hyperparameters were selected on the "
   "last 12.5% of the training block (1,724 rows) as a time-ordered validation set; the final test block was never "
   "used for selection. Grids covered learning rate, depth, leaf size and L2 for the BDT, and width, L2 and learning "
   "rate for the MLP.")
story.append(P(
    "<b>Matching wall-clock time required an explicit choice.</b> HistGradientBoosting enables early stopping "
    "automatically above 10,000 rows and is intrinsically about an order of magnitude faster, so adding iterations "
    "does not linearly increase its runtime and simply chasing the MLP clock would overfit. The MLP was set to a "
    "near-optimal medium network; the BDT used a small learning rate with many iterations (keeping the statistical "
    "budget lr \u00d7 iterations near its optimum) with early stopping disabled, and its iteration count was "
    "calibrated until full-training times agreed within about 6%."))
table_block([
    ["Hyperparameter", "BDT (final)", "MLP (final)"],
    ["Model", "HistGradientBoostingRegressor", "MLPRegressor, hidden (96, 64), ReLU"],
    ["Learning rate", "0.01072", "0.003 (initial)"],
    ["Iterations / epochs", "3,264; early stopping off", "max 200; early stopping on; stopped at 120"],
    ["Capacity", "max_depth 6, min_samples_leaf 20", "two hidden layers of 96 and 64 units"],
    ["Regularization", "L2 = 1.0", "alpha = 0.001"],
    ["Batching / validation", "\u2014", "batch 256; validation_fraction 0.1; patience 15"],
    ["Random seed", "42", "42"],
], [4.3 * cm, 6.45 * cm, 6.45 * cm],
    "<b>Table 3. A small learning rate with many iterations brings the two models to comparable training cost.</b> "
    "Final hyperparameters chosen on the last 12.5% of the training block (chronological validation); the test "
    "block was never used for selection.")

# ============================ 6 ============================
h1(6, "Final Evaluation", table_flow([
    ["Metric", "BDT", "MLP"],
    ["Training time (s)", f"{B['train_time_s']:.2f}", f"{M['train_time_s']:.2f}"],
    ["MSE, train", f"{B['mse_train']:,.1f}", f"{M['mse_train']:,.1f}"],
    ["MSE, test", f"{B['mse_test']:,.1f}", f"{M['mse_test']:,.1f}"],
    ["RMSE, test", f"{B['rmse_test']:.2f}", f"{M['rmse_test']:.2f}"],
    ["R<super>2</super>, train", f"{B['r2_train']:.4f}", f"{M['r2_train']:.4f}"],
    ["R<super>2</super>, test", f"{B['r2_test']:.4f}", f"{M['r2_test']:.4f}"],
    ["Train-to-test MSE gap", f"{gap_b:,.0f}", f"{gap_m:,.0f}"],
], [6.2 * cm, 5.5 * cm, 5.5 * cm],
    "<b>Table 4. The BDT wins on the unseen future period; the MLP wins only on the training data.</b> Final "
    "results on cleaned data with matched training time. Bold marks the better value of each comparison (lower MSE "
    "and RMSE, higher R<super>2</super>, smaller gap). The MLP's lower training error combined with its larger test "
    "gap is the overfitting signature.",
    bold={(2, 2), (3, 1), (4, 1), (5, 2), (6, 1), (7, 1)}))
figure("fig4_final_scatter.png",
       "<b>Figure 4. After cleaning, both models follow the identity line and the corruption trail is gone; the MLP "
       "transfers less well.</b> Predicted versus actual on shared 0\u20131,020 axes for BDT (a, b) and MLP (c, d), "
       "with train and test MSE and R<super>2</super> in each panel title. The MLP training cloud (c) is visibly "
       "tighter than its test cloud (d), whereas the BDT clouds (a, b) are more similar.",
       max_w=14.2 * cm, max_h=13.8 * cm)
figure("fig5_errors.png",
       "<b>Figure 5. The MLP's excess test error comes from a positive bias and a larger generalization gap.</b> "
       "(a) Test residual distributions: BDT mean \u221225.0, MLP mean +39.5; both have standard deviation "
       "\u2248 73. (b) Train and test MSE; the gap is 4,752 for the BDT and 6,133 for the MLP.",
       max_w=16.5 * cm, max_h=8.5 * cm)

# ============================ 7 ============================
h1(7, "Discussion and Conclusion",
   f"<b>Which regressor performs better?</b> On the held-out future test period the <b>BDT wins</b>: test MSE "
    f"{B['mse_test']:,.0f} vs {M['mse_test']:,.0f} (RMSE {B['rmse_test']:.1f} vs {M['rmse_test']:.1f}; "
    f"R<super>2</super> {B['r2_test']:.3f} vs {M['r2_test']:.3f}) at essentially equal cost "
    f"({B['train_time_s']:.2f} s vs {M['train_time_s']:.2f} s). The MLP's excess error is largely systematic: its "
    "positive mean residual (+39.5 counts) indicates over-prediction under temporal drift, whereas the BDT is closer "
    "to unbiased (\u221225.0); both have similar residual spread (about 73).")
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
story.append(HRFlowable(width="100%", thickness=0.6, color=NAVY, spaceAfter=6))
story.append(P(
    "<b>Reproducibility.</b> Python 3.11 with pandas, scikit-learn 1.9 and matplotlib; random_state = 42 throughout; "
    "preprocessing fit on training data only; chronological split (shuffle = False). Scripts 01\u201309 and the "
    "analysis artifacts are retained in the src/, results/metrics/ and results/figures/ folders.", SMALL))

# ============================ APPENDIX ============================
story.append(PageBreak())
appendix_heading("Appendix A. Reproduction Environment")
story.append(P(
    "Every number, table and figure in this report is produced by the nine numbered scripts in <i>src/</i> "
    "using a single Python 3.11.2 interpreter in a project-local virtual environment (<i>.venv</i>). The "
    "environment was created with <i>--system-site-packages</i> and inherits the pinned packages listed in "
    "<i>requirements.txt</i>; exact versions are recorded in Table A1. Random seeds are fixed at 42, all "
    "preprocessing is fitted on the training block only, and the chronological split is never shuffled."))
table_block([
    ["Component", "Version / setting"],
    ["Python", "3.11.2 (64-bit), project-local .venv"],
    ["Numerical stack", "numpy 2.4.6; pandas 3.0.3; scipy 1.17.1"],
    ["Machine learning", "scikit-learn 1.9.1"],
    ["Figures and PDF", "matplotlib 3.11.1; Pillow 13.0.0; reportlab 5.1.3"],
    ["PDF verification", "pymupdf 1.28.2"],
    ["Reproducibility", "random_state = 42; chronological 80/20 split (shuffle = False)"],
], [4.6 * cm, 12.6 * cm],
    "<b>Table A1. Software environment and settings used for every reported result.</b> "
    "Versions match <i>requirements.txt</i>; all outputs are written under <i>data/processed</i>, "
    "<i>results/metrics</i>, <i>results/figures</i> and <i>docs</i>.")
story.append(Paragraph("A.1&nbsp;&nbsp;Reproduction commands", H2))
story.append(P(
    "From the project root in PowerShell, the pipeline is executed in numerical order. Scripts 01\u201304 perform "
    "the audit, diagnosis, baseline fit and corruption detection; 05\u201307 clean, tune, match training time and "
    "evaluate; 08\u201309 regenerate the figures and this PDF."))
code_block(r"""
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$py = ".\.venv\Scripts\python.exe"
& $py src\01_data_audit_eda.py
& $py src\02_baseline_diagnosis.py
& $py src\03_baseline_models.py
& $py src\04_outlier_detection.py
& $py src\05_hyperparameter_tuning.py
& $py src\06_time_matching.py
& $py src\07_final_evaluation.py
& $py src\08_make_figures.py
& $py src\09_build_report.py
""", "<b>Listing A1. PowerShell reproduction sequence (scripts 01\u201309).</b> "
     "The virtual environment is created once; scripts 05\u201306 contain the grid search and time calibration.")

story.append(PageBreak())
appendix_heading("Appendix B. Key Code")
story.append(P(
    "Appendix B reproduces the most important code paths behind the three central claims of the paper: "
    "leakage-free chronological preprocessing, detection of the factor-8 corruption, and the cleaned, time-matched "
    "model comparison. Excerpts are lightly compacted for presentation; the complete runnable scripts are in "
    "<i>src/01</i>\u2013<i>09</i>."))
code_block(r"""
cat = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
num = ["temp", "atemp", "hum", "windspeed"]
y = clean["cnt"].values
n = len(clean)
n_train = int(n * 0.8)
tr = np.arange(n_train)
te = np.arange(n_train, n)

scaler = StandardScaler().fit(clean.iloc[tr][num])
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(clean.iloc[tr][cat])
def make_X(idx):
    b = clean.iloc[idx]
    return np.hstack([scaler.transform(b[num]), encoder.transform(b[cat])])
X_train, X_test = make_X(tr), make_X(te)
y_train, y_test = y[tr], y[te]
""", "<b>Listing B1. Chronological 80/20 split with preprocessing fitted on the training block only</b> "
     "(excerpt from <i>src/07_final_evaluation.py</i>).",
     heading="B.1&nbsp;&nbsp;Chronological split and training-only preprocessing")

code_block(r"""
obvious = df.index[df["cnt"] > 977]
clean = df["cnt"] <= 977
model = HistGradientBoostingRegressor(learning_rate=0.08, max_iter=400, max_depth=None,
                                      min_samples_leaf=20, l2_regularization=1.0, random_state=42)
model.fit(X_all[clean.values], df.loc[clean, "cnt"])
pred = pd.Series(model.predict(X_all), index=df.index)
p = pred.clip(lower=1.0)
ratio = df["cnt"] / p

region = clean & (df["cnt"] >= 120) & (ratio > 3.5)
n_region = int(region.sum())
n_div8_region = int((df.loc[region, "cnt"] % 8 == 0).sum())
bulk_rate = float((df.loc[clean & (df["cnt"] >= 120), "cnt"] % 8 == 0).mean())

flag = (df["cnt"] % 8 == 0) & (df["cnt"] >= 120) & (ratio > 3.5) & \
       (df["cnt"] / 8 >= 0.4 * p) & (df["cnt"] / 8 <= 2.2 * p + 10)
hidden = df.index[flag & clean]
removed = sorted(set(obvious.tolist()) | set(hidden.tolist()))
""", "<b>Listing B2. Robust-prediction detector for the factor-8 corruption and enrichment check</b> "
     "(excerpt from <i>src/04_outlier_detection.py</i>).",
     heading="B.2&nbsp;&nbsp;Factor-8 corruption detector")

code_block(r"""
corrupt = pd.read_csv(REMOVED_CSV)["removed_index"].tolist()
dup_second = df.index[df.duplicated(keep="first")].tolist()
remove = sorted(set(corrupt) | set(dup_second))
clean = df.drop(index=remove).reset_index(drop=True)

mc = tune["best_mlp_cfg"]
mlp_cfg = dict(hidden_layer_sizes=eval(mc["hidden_layer_sizes"]), alpha=float(mc["alpha"]),
               learning_rate_init=float(mc["learning_rate_init"]), activation="relu",
               batch_size=int(mc["batch_size"]), early_stopping=True,
               max_iter=int(mc["max_iter"]), validation_fraction=float(mc["validation_fraction"]),
               n_iter_no_change=int(mc["n_iter_no_change"]), random_state=42)
bc = tune["best_bdt_cfg_before_match"]
bdt_cfg = dict(learning_rate=float(bc["learning_rate"]),
               max_depth=None if bc["max_depth"] == "None" else int(bc["max_depth"]),
               min_samples_leaf=int(bc["min_samples_leaf"]),
               l2_regularization=float(bc["l2_regularization"]),
               max_iter=int(tune["bdt_matched_max_iter"]),
               early_stopping=False, random_state=42)

for name, cfg, cls in [("BDT", bdt_cfg, HistGradientBoostingRegressor),
                       ("MLP", mlp_cfg, MLPRegressor)]:
    m = cls(**cfg)
    t0 = time.perf_counter()
    m.fit(X_train, y_train)
    ft = time.perf_counter() - t0
    ptr, pte = m.predict(X_train), m.predict(X_test)
    results["models"][name] = {
        "train_time_s": round(ft, 4),
        "mse_train": round(float(mean_squared_error(y_train, ptr)), 2),
        "mse_test": round(float(mean_squared_error(y_test, pte)), 2),
        "rmse_test": round(float(np.sqrt(mean_squared_error(y_test, pte))), 2),
        "r2_train": round(float(r2_score(y_train, ptr)), 4),
        "r2_test": round(float(r2_score(y_test, pte)), 4),
    }
""", "<b>Listing B3. Corrupted/duplicate row removal, final configurations and common evaluation loop</b> "
     "(excerpts from <i>src/05_hyperparameter_tuning.py</i> and <i>src/07_final_evaluation.py</i>).",
     heading="B.3&nbsp;&nbsp;Cleaning, final models and evaluation loop")

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("TNR", 9.5)
    canvas.setFillColor(BLACK)
    canvas.drawCentredString(A4[0] / 2, 1.05 * cm, str(doc.page))
    canvas.restoreState()

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm,
                        topMargin=1.7 * cm, bottomMargin=1.9 * cm,
                        title="Final Exam Report - BDT vs MLP Bike Rental Regression (v3)",
                        author="Data Analysis Final Exam")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written:", OUT, "size", OUT.stat().st_size)