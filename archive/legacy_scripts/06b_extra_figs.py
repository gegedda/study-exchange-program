# -*- coding: utf-8 -*-
"""Step 6b: error-analysis figures (residuals + overfitting gap) for the report."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORK = Path(r"C:\Users\DELL\Desktop\交换课程项目\FinalProject_work")
FIG = WORK / "figures"
d = np.load(WORK / "final_preds.npz")
res = json.loads((WORK / "final_results.json").read_text(encoding="utf-8"))
y_test = d["y_test"]
rb = d["bdt_test"] - y_test
rm = d["mlp_test"] - y_test

# fig11: residual histograms + residual vs actual
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
bins = np.linspace(-400, 400, 81)
axes[0].hist(rb.clip(-400, 400), bins=bins, alpha=0.55, label=f"BDT (std={rb.std():.0f})", color="#4878a8")
axes[0].hist(rm.clip(-400, 400), bins=bins, alpha=0.55, label=f"MLP (std={rm.std():.0f})", color="#c44e52")
axes[0].axvline(0, color="k", lw=0.8)
axes[0].set_xlabel("test residual (predicted - actual)"); axes[0].set_ylabel("count")
axes[0].set_title("Test-set residual distributions"); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].scatter(y_test, rb, s=4, alpha=0.3, label="BDT", color="#4878a8")
axes[1].scatter(y_test, rm, s=4, alpha=0.3, label="MLP", color="#c44e52")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xlabel("actual cnt"); axes[1].set_ylabel("residual")
axes[1].set_title("Residuals vs actual (test)"); axes[1].legend(); axes[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "fig11_residual_analysis.png", dpi=160); plt.close(fig)

# fig12: train/test MSE grouped bars (overfitting gap)
fig, ax = plt.subplots(figsize=(8.5, 4.8))
models = ["BDT", "MLP"]
tr = [res["models"][m]["mse_train"] for m in models]
te = [res["models"][m]["mse_test"] for m in models]
x = np.arange(2); w = 0.36
b1 = ax.bar(x - w/2, tr, w, label="Train MSE", color="#55a868")
b2 = ax.bar(x + w/2, te, w, label="Test MSE", color="#4878a8")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 80, f"{b.get_height():.0f}",
                ha="center", va="bottom", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(models)
ax.set_ylabel("MSE"); ax.set_title("Training vs test MSE: the generalization gap")
ax.legend(); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(FIG / "fig12_overfitting_gap.png", dpi=160); plt.close(fig)
print("extra figures done; BDT resid std", round(rb.std(), 1), "MLP", round(rm.std(), 1))
print("BDT mean resid", round(rb.mean(), 1), "MLP mean resid", round(rm.mean(), 1))