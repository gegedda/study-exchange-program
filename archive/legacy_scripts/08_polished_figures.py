# -*- coding: utf-8 -*-
"""Polished, publication-style figure suite (v2).
Design: Okabe-Ito color-safe palette, minimal spines, panel labels, honest zero baselines.
All numbers come from the saved data/artifacts; no data values are altered for display.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\DELL\Desktop\交换课程项目")
WORK = BASE / "FinalProject_work"
OUT = WORK / "figures_v2"
OUT.mkdir(exist_ok=True)

# ---------- design tokens ----------
BLUE, VERM, GREEN, ORANGE, PURPLE, GRAY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#999999"
DARK = "#222222"
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5, "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "axes.linewidth": 0.7, "axes.edgecolor": "#555555",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E8E8E8", "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 7.8,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 300, "pdf.fonttype": 42,
})

def panel(ax, letter, title=None):
    if title is not None:
        ax.set_title(r"$\mathbf{(%s)}$  %s" % (letter, title), loc="left",
                     fontsize=9.4, color=DARK, pad=4)
    else:
        ax.text(-0.14, 1.02, f"({letter})", transform=ax.transAxes,
                fontsize=10, fontweight="bold", color=DARK, va="bottom", ha="left")

def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", name)

raw = pd.read_csv(BASE / "FinalProject_data" / "FinalProject_data.csv")
clean = pd.read_csv(WORK / "clean_data.csv")
removed = pd.read_csv(WORK / "removed_rows.csv")["removed_index"].tolist()
base_res = json.loads((WORK / "baseline_results.json").read_text(encoding="utf-8"))
det = json.loads((WORK / "detector_results.json").read_text(encoding="utf-8"))
fin = json.loads((WORK / "final_results.json").read_text(encoding="utf-8"))
pred = np.load(WORK / "final_preds.npz")
bp = np.load(WORK / "baseline_preds.npz")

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
        ax.set_xticklabels(CAT_LABEL.get(col, [str(v) for v in vc.index]), fontsize=5.8)
        if col == "hr":
            ax.set_xticks(range(0, 24, 3))
            ax.set_xticklabels([str(h) for h in range(0, 24, 3)])
        ax.set_title(col, fontsize=8.2, color=DARK)
        ax.grid(axis="x", visible=False)
    else:
        color = VERM if col == "cnt" else BLUE
        ax.hist(raw[col].dropna(), bins=48, color=color, edgecolor="none")
        ax.set_title(col + ("  (target)" if col == "cnt" else ""), fontsize=8.2,
                     color=VERM if col == "cnt" else DARK, fontweight="bold" if col == "cnt" else "normal")
        ax.tick_params(labelsize=6.2)
        if col == "cnt":
            ax.text(0.96, 0.86, "max = 6712\n(clean body ≤ 977)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.4, color=VERM)
for ax in axes.ravel()[len(raw.columns):]:
    ax.axis("off")
fig.align_labels()
fig.tight_layout(h_pad=1.1, w_pad=0.9)
save(fig, "fig1_overview.png")

# ============ Figure 2: demand rhythms ============
fig = plt.figure(figsize=(7.3, 2.95))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.28)
ax0 = fig.add_subplot(gs[0, 0])
for wd, color, label in [(1, BLUE, "Working day"), (0, VERM, "Non-working day")]:
    sub = clean[clean["workingday"] == wd]
    g = sub.groupby("hr")["cnt"]
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    ax0.fill_between(med.index, q1, q3, color=color, alpha=0.15, linewidth=0)
    ax0.plot(med.index, med.values, color=color, lw=1.8, label=label)
ax0.set_xlabel("Hour of day"); ax0.set_ylabel("Median rentals (cnt)")
ax0.set_xticks(range(0, 24, 3)); ax0.legend(loc="upper left")
panel(ax0, "a", "Daily profile (median + IQR)")

ax1 = fig.add_subplot(gs[0, 1])
piv = clean.pivot_table(index="weekday", columns="hr", values="cnt", aggfunc="median")
im = ax1.imshow(piv.values, aspect="auto", cmap="viridis", origin="upper", interpolation="nearest")
ax1.set_xlabel("Hour of day"); ax1.set_ylabel("Day of week")
ax1.set_xticks(range(0, 24, 3)); ax1.set_yticks(range(7))
ax1.set_yticklabels(["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.02)
cb.set_label("Median cnt", fontsize=7.8); cb.ax.tick_params(labelsize=7)
ax1.grid(visible=False)
panel(ax1, "b", "Hour × weekday median demand")
save(fig, "fig2_rhythms.png")

# ============ Figure 3: anomaly diagnosis & cleaning evidence ============
pred_full = pd.Series(index=raw.index, dtype=float)
pred_full.loc[bp["train_idx"]] = bp["bdt_train"]
pred_full.loc[bp["test_idx"]] = bp["bdt_test"]
flag = raw.index.isin(removed)

fig = plt.figure(figsize=(7.3, 2.75))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42)

ax0 = fig.add_subplot(gs[0, 0])
ax0.scatter(raw.loc[~flag, "cnt"], pred_full[~flag], s=4, alpha=0.22, color=BLUE,
            edgecolors="none", rasterized=True, label="Normal rows")
ax0.scatter(raw.loc[flag, "cnt"], pred_full[flag], s=7, alpha=0.75, color=VERM,
            edgecolors="white", linewidths=0.2, label="Flagged ×8 rows", rasterized=True)
lim = 7000
ax0.plot([0, lim], [0, lim], ls="--", color=DARK, lw=1.0)
ax0.plot([0, lim], [0, lim / 8], ls=":", color=GREEN, lw=1.4)
ax0.text(4300, 4300 / 8 + 260, "y = x/8", color=GREEN, fontsize=7.5, rotation=7)
ax0.set_xlim(0, lim); ax0.set_ylim(0, lim)
ax0.set_xlabel("Actual cnt"); ax0.set_ylabel("Predicted cnt")
ax0.legend(loc="upper left", markerscale=2.2, frameon=True, framealpha=0.85,
            edgecolor="none", facecolor="white")
panel(ax0, "a", "Baseline BDT: predicted vs actual")

ax1 = fig.add_subplot(gs[0, 1])
vals = [det["bulk_div8_rate_cnt_ge120"] * 100, det["region_div8_fraction"] * 100]
bars = ax1.bar([0, 1], vals, color=[BLUE, VERM], width=0.62)
for b, v in zip(bars, vals):
    ax1.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
ax1.set_xticks([0, 1]); ax1.set_xticklabels(["Bulk\n(cnt≥120)", "High-residual\nregion"], fontsize=7.2)
ax1.set_ylabel("Divisible by 8 (%)"); ax1.set_ylim(0, 108)
panel(ax1, "b", "Divisibility signature")

ax2 = fig.add_subplot(gs[0, 2])
comp = [94, det["n_hidden_flagged"], 2]
labels = ["Obvious\ncnt>977", "Hidden\ncnt≤977", "Exact\nduplicates"]
bars = ax2.bar(range(3), comp, color=[VERM, ORANGE, GRAY], width=0.62)
for b, v in zip(bars, comp):
    ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", fontsize=8, fontweight="bold")
ax2.set_xticks(range(3)); ax2.set_xticklabels(labels, fontsize=7.2)
ax2.set_ylabel("Rows removed"); ax2.set_ylim(0, 108)
panel(ax2, "c", "Cleaning log: 137 rows")
save(fig, "fig3_anomaly.png")

# ============ Figure 4: final predicted vs actual (2x2) ============
fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.6), sharex=True, sharey=True)
lim = 1020
specs = [
    (0, 0, "BDT", "Train", pred["y_train"], pred["bdt_train"], BLUE),
    (0, 1, "BDT", "Test", pred["y_test"], pred["bdt_test"], BLUE),
    (1, 0, "MLP", "Train", pred["y_train"], pred["mlp_train"], VERM),
    (1, 1, "MLP", "Test", pred["y_test"], pred["mlp_test"], VERM),
]
for r, c, model, split, yt, yp, color in specs:
    ax = axes[r, c]
    ax.scatter(yt, yp, s=5, alpha=0.30, color=color, edgecolors="none", rasterized=True)
    ax.plot([0, lim], [0, lim], ls="--", color=DARK, lw=1.0)
    mse = float(np.mean((yt - yp) ** 2))
    ss_res = np.sum((yt - yp) ** 2); ss_tot = np.sum((yt - yt.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    ax.text(0.05, 0.95, f"MSE = {mse:,.0f}\nR² = {r2:.3f}", transform=ax.transAxes,
            va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", alpha=0.85))
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    if r == 1:
        ax.set_xlabel("Actual cnt")
    if c == 0:
        ax.set_ylabel("Predicted cnt")
    panel(ax, chr(ord("a") + r * 2 + c), f"{model} — {split}")
fig.tight_layout(h_pad=1.4, w_pad=0.9)
save(fig, "fig4_final_scatter.png")

# ============ Figure 5: residuals + generalization gap ============
fig = plt.figure(figsize=(7.3, 2.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.30)

ax0 = fig.add_subplot(gs[0, 0])
rb = pred["bdt_test"] - pred["y_test"]
rm = pred["mlp_test"] - pred["y_test"]
bins = np.linspace(-320, 320, 70)
ax0.hist(rb, bins=bins, color=BLUE, alpha=0.55, label=f"BDT (mean {rb.mean():+.1f}, sd {rb.std():.0f})")
ax0.hist(rm, bins=bins, color=VERM, alpha=0.50, label=f"MLP (mean {rm.mean():+.1f}, sd {rm.std():.0f})")
ax0.axvline(0, color=DARK, lw=1.0, ls="--")
ax0.set_xlabel("Test residual (predicted − actual)"); ax0.set_ylabel("Count")
ax0.legend(loc="upper left")
panel(ax0, "a", "Test residual distributions")

ax1 = fig.add_subplot(gs[0, 1])
models = ["BDT", "MLP"]
tr = [fin["models"][m]["mse_train"] for m in models]
te = [fin["models"][m]["mse_test"] for m in models]
x = np.arange(2); w = 0.36
b1 = ax1.bar(x - w / 2, tr, w, color=GREEN, label="Train MSE")
b2 = ax1.bar(x + w / 2, te, w, color=BLUE, label="Test MSE")
for bars in (b1, b2):
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 110,
                 f"{b.get_height():,.0f}", ha="center", fontsize=7.4)
for xi, gap in zip(x, [te[0] - tr[0], te[1] - tr[1]]):
    ax1.annotate(f"gap {gap:,.0f}", xy=(xi + w / 2, te[xi] + 650), ha="center",
                 fontsize=7.4, color=VERM, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(models)
ax1.set_ylabel("MSE"); ax1.set_ylim(0, 8200)
ax1.legend(loc="upper left")
panel(ax1, "b", "Train-to-test generalization gap")
save(fig, "fig5_errors.png")

print("ALL DONE")