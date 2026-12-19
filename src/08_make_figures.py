# -*- coding: utf-8 -*-
"""v3 publication-style figures: Times New Roman, cool palette, legends outside data,
declarative panel titles. Data and numbers are unchanged from the analysis artifacts."""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_paths import CLEAN_CSV, FIGURES as OUT, METRICS, RAW_CSV, REMOVED_CSV

# ---------- cool palette ----------
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
PURPLE = "#6A3D9A"
NAVY = "#1B3A5C"
BLACK = "#111111"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.8,
    "axes.titlesize": 10.2, "axes.labelsize": 9.8,
    "xtick.labelsize": 8.6, "ytick.labelsize": 8.6,
    "axes.linewidth": 0.7, "axes.edgecolor": BLACK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#D9E4EE", "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.4,
    "text.color": BLACK, "axes.labelcolor": BLACK,
    "xtick.color": BLACK, "ytick.color": BLACK,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 300, "pdf.fonttype": 42,
})

def panel(ax, letter, title, size=10.0):
    ax.set_title(r"$\mathbf{(%s)}$  %s" % (letter, title), loc="left",
                 fontsize=size, color=BLACK, pad=7)

def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", name)

raw = pd.read_csv(RAW_CSV)
clean = pd.read_csv(CLEAN_CSV)
removed = pd.read_csv(REMOVED_CSV)["removed_index"].tolist()
det = json.loads((METRICS / "detector_results.json").read_text(encoding="utf-8"))
fin = json.loads((METRICS / "final_results.json").read_text(encoding="utf-8"))
pred = np.load(METRICS / "final_preds.npz")
bp = np.load(METRICS / "baseline_preds.npz")

CAT = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
CAT_LABEL = {
    "season": ["1", "2", "3", "4"], "yr": ["2011", "2012"], "mnth": [str(m) for m in range(1, 13)],
    "hr": [str(h) for h in range(24)], "holiday": ["no", "yes"], "weekday": ["S", "M", "T", "W", "T", "F", "S"],
    "workingday": ["no", "yes"], "weathersit": ["1", "2", "3", "4"],
}

# ============ Figure 1: all-feature small multiples ============
fig, axes = plt.subplots(4, 4, figsize=(7.3, 6.4))
for ax, col in zip(axes.ravel(), raw.columns):
    if col in CAT:
        vc = raw[col].value_counts().sort_index()
        ax.bar(range(len(vc)), vc.values, color=BLUE, width=0.78)
        ax.set_xticks(range(len(vc)))
        ax.set_xticklabels(CAT_LABEL.get(col, [str(v) for v in vc.index]), fontsize=6.0)
        if col == "hr":
            ax.set_xticks(range(0, 24, 3))
            ax.set_xticklabels([str(h) for h in range(0, 24, 3)])
        ax.set_title(col, fontsize=8.8, color=BLACK)
        ax.grid(axis="x", visible=False)
    else:
        color = NAVY if col == "cnt" else BLUE
        ax.hist(raw[col].dropna(), bins=48, color=color, edgecolor="none")
        ax.set_title(col + ("  (target)" if col == "cnt" else ""), fontsize=8.8, color=BLACK,
                     fontweight="bold" if col == "cnt" else "normal")
        ax.tick_params(labelsize=6.6)
        if col == "cnt":
            ax.text(0.96, 0.86, "max = 6,712\nclean bulk \u2264 977", transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.6, color=NAVY)
for ax in axes.ravel()[len(raw.columns):]:
    ax.axis("off")
fig.align_labels()
fig.tight_layout(h_pad=1.1, w_pad=0.9)
save(fig, "fig1_overview.png")

# ============ Figure 2: demand rhythms ============
fig = plt.figure(figsize=(7.3, 3.15))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.30)
ax0 = fig.add_subplot(gs[0, 0])
for wd, color, label in [(1, BLUE, "Working day"), (0, TEAL, "Non-working day")]:
    sub = clean[clean["workingday"] == wd]
    g = sub.groupby("hr")["cnt"]
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    ax0.fill_between(med.index, q1, q3, color=color, alpha=0.14, linewidth=0)
    ax0.plot(med.index, med.values, color=color, lw=1.8, label=label)
ax0.set_xlabel("Hour of day"); ax0.set_ylabel("Median rentals (cnt)")
ax0.set_xticks(range(0, 24, 3))
ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False)
panel(ax0, "a", "Working days show two commuting peaks")

ax1 = fig.add_subplot(gs[0, 1])
piv = clean.pivot_table(index="weekday", columns="hr", values="cnt", aggfunc="median")
im = ax1.imshow(piv.values, aspect="auto", cmap="Blues", origin="upper", interpolation="nearest")
ax1.set_xlabel("Hour of day"); ax1.set_ylabel("Day of week")
ax1.set_xticks(range(0, 24, 3)); ax1.set_yticks(range(7))
ax1.set_yticklabels(["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.02)
cb.set_label("Median cnt", fontsize=8.4); cb.ax.tick_params(labelsize=7.6)
ax1.grid(visible=False)
panel(ax1, "b", "Rush hours dominate Monday to Friday")
save(fig, "fig2_rhythms.png")

# ============ Figure 3: anomaly diagnosis & cleaning evidence ============
pred_full = pd.Series(index=raw.index, dtype=float)
pred_full.loc[bp["train_idx"]] = bp["bdt_train"]
pred_full.loc[bp["test_idx"]] = bp["bdt_test"]
flag = raw.index.isin(removed)

fig = plt.figure(figsize=(7.3, 3.15))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.44)

ax0 = fig.add_subplot(gs[0, 0])
ax0.scatter(raw.loc[~flag, "cnt"], pred_full[~flag], s=4, alpha=0.22, color=BLUE,
            edgecolors="none", rasterized=True, label="Normal rows")
ax0.scatter(raw.loc[flag, "cnt"], pred_full[flag], s=7, alpha=0.80, color=PURPLE,
            edgecolors="white", linewidths=0.2, label="Flagged \u00d78 rows", rasterized=True)
lim = 7000
ax0.plot([0, lim], [0, lim], ls="--", color=BLACK, lw=1.0)
ax0.plot([0, lim], [0, lim / 8], ls=":", color=TEAL, lw=1.6)
ax0.text(4300, 4300 / 8 + 260, "y = x/8", color=TEAL, fontsize=8.2, rotation=8)
ax0.set_xlim(0, lim); ax0.set_ylim(0, lim)
ax0.set_xlabel("Actual cnt"); ax0.set_ylabel("Predicted cnt")
ax0.legend(loc="upper center", bbox_to_anchor=(0.55, -0.32), ncol=2, frameon=False,
           markerscale=2.2, handletextpad=0.4, columnspacing=1.2)
panel(ax0, "a", "Predictions trail along y = x/8", size=9.6)

ax1 = fig.add_subplot(gs[0, 1])
vals = [det["bulk_div8_rate_cnt_ge120"] * 100, det["region_div8_fraction"] * 100]
bars = ax1.bar([0, 1], vals, color=[BLUE, PURPLE], width=0.62)
for b, v in zip(bars, vals):
    ax1.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=8.6, fontweight="bold")
ax1.set_xticks([0, 1]); ax1.set_xticklabels(["Bulk\n(cnt \u2265 120)", "High-residual\nregion"], fontsize=7.8)
ax1.set_ylabel("Divisible by 8 (%)"); ax1.set_ylim(0, 112)
panel(ax1, "b", "95.3% divisible by 8", size=9.6)

ax2 = fig.add_subplot(gs[0, 2])
comp = [94, det["n_hidden_flagged"], 2]
labels = ["Obvious\ncnt > 977", "Hidden\ncnt \u2264 977", "Exact\nduplicates"]
bars = ax2.bar(range(3), comp, color=[PURPLE, SKY, NAVY], width=0.62)
for b, v in zip(bars, comp):
    ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, str(v), ha="center", fontsize=8.6, fontweight="bold")
ax2.set_xticks(range(3)); ax2.set_xticklabels(labels, fontsize=7.8)
ax2.set_ylabel("Rows removed"); ax2.set_ylim(0, 112)
panel(ax2, "c", "137 rows removed", size=9.6)
save(fig, "fig3_anomaly.png")

# ============ Figure 4: final predicted vs actual (2x2) ============
fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.8), sharex=True, sharey=True)
lim = 1020
specs = [
    (0, 0, "BDT", "Train", pred["y_train"], pred["bdt_train"], BLUE),
    (0, 1, "BDT", "Test", pred["y_test"], pred["bdt_test"], BLUE),
    (1, 0, "MLP", "Train", pred["y_train"], pred["mlp_train"], TEAL),
    (1, 1, "MLP", "Test", pred["y_test"], pred["mlp_test"], TEAL),
]
for r, c, model, split, yt, yp, color in specs:
    ax = axes[r, c]
    ax.scatter(yt, yp, s=5, alpha=0.30, color=color, edgecolors="none", rasterized=True)
    ax.plot([0, lim], [0, lim], ls="--", color=BLACK, lw=1.0)
    mse = float(np.mean((yt - yp) ** 2))
    ss_res = np.sum((yt - yp) ** 2); ss_tot = np.sum((yt - yt.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    if r == 1:
        ax.set_xlabel("Actual cnt")
    if c == 0:
        ax.set_ylabel("Predicted cnt")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    panel(ax, chr(ord("a") + r * 2 + c), f"{model}, {split.lower()}: MSE {mse:,.0f}, R\u00b2 {r2:.3f}")
fig.tight_layout(h_pad=1.5, w_pad=0.9)
save(fig, "fig4_final_scatter.png")

# ============ Figure 5: residuals + generalization gap ============
fig = plt.figure(figsize=(7.3, 3.15))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.30)

ax0 = fig.add_subplot(gs[0, 0])
rb = pred["bdt_test"] - pred["y_test"]
rm = pred["mlp_test"] - pred["y_test"]
bins = np.linspace(-320, 320, 70)
ax0.hist(rb, bins=bins, color=BLUE, alpha=0.55, label=f"BDT (mean \u221225.0, sd 73)")
ax0.hist(rm, bins=bins, color=TEAL, alpha=0.55, label=f"MLP (mean +39.5, sd 73)")
ax0.axvline(0, color=BLACK, lw=1.0, ls="--")
ax0.set_xlabel("Test residual (predicted \u2212 actual)"); ax0.set_ylabel("Count")
ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=False)
panel(ax0, "a", "MLP residuals shift positive")

ax1 = fig.add_subplot(gs[0, 1])
models = ["BDT", "MLP"]
tr = [fin["models"][m]["mse_train"] for m in models]
te = [fin["models"][m]["mse_test"] for m in models]
x = np.arange(2); w = 0.36
b1 = ax1.bar(x - w / 2, tr, w, color=SKY, label="Train MSE")
b2 = ax1.bar(x + w / 2, te, w, color=BLUE, label="Test MSE")
for bars in (b1, b2):
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 110,
                 f"{b.get_height():,.0f}", ha="center", fontsize=8.4)
for xi, gap in zip(x, [te[0] - tr[0], te[1] - tr[1]]):
    ax1.annotate(f"gap {gap:,.0f}", xy=(xi + w / 2, te[xi] + 650), ha="center",
                 fontsize=8.4, color=PURPLE, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(models)
ax1.set_ylabel("MSE"); ax1.set_ylim(0, 8400)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False)
panel(ax1, "b", "MLP shows the larger overfitting gap")
save(fig, "fig5_errors.png")

print("ALL DONE")