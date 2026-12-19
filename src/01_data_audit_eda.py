# -*- coding: utf-8 -*-
"""Step 1: Load the bike-sharing data, run integrity checks, and plot every feature and the target."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_paths import FIGURES_EXPLORATORY as FIG, METRICS, RAW_CSV

df = pd.read_csv(RAW_CSV)

report = {}
report["shape"] = list(df.shape)
report["columns"] = list(df.columns)
report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
report["missing_per_column"] = df.isna().sum().to_dict()
report["n_full_duplicates"] = int(df.duplicated().sum())
report["describe"] = df.describe().round(4).to_dict()

# ---- domain validity checks -------------------------------------------------
cat_ranges = {
    "season": (1, 4), "yr": (0, 1), "mnth": (1, 12), "hr": (0, 23),
    "holiday": (0, 1), "weekday": (0, 6), "workingday": (0, 1), "weathersit": (1, 4),
}
validity = {}
for col, (lo, hi) in cat_ranges.items():
    vals = sorted(df[col].unique().tolist())
    bad = df[(df[col] < lo) | (df[col] > hi) | (df[col] % 1 != 0)]
    validity[col] = {"unique": vals, "n_out_of_range": int(len(bad))}
for col in ["temp", "atemp", "hum", "windspeed"]:
    bad = df[(df[col] < 0) | (df[col] > 1)]
    validity[col] = {
        "min": float(df[col].min()), "max": float(df[col].max()),
        "n_out_of_0_1": int(len(bad)),
    }
validity["cnt"] = {
    "min": int(df["cnt"].min()), "max": int(df["cnt"].max()),
    "n_negative": int((df["cnt"] < 0).sum()),
    "n_non_integer": int((df["cnt"] % 1 != 0).sum()),
}
report["validity"] = validity

# ---- chronological structure ------------------------------------------------
# rows should advance hour by hour; check (yr, mnth, hr) monotonic pattern
seq = df[["yr", "mnth", "hr"]].copy()
expected_hr = np.arange(len(df)) % 24
report["hr_matches_row_mod24"] = bool((df["hr"].values == expected_hr).all())
# count rows per (yr, mnth) block
report["rows_per_yr_mnth"] = df.groupby(["yr", "mnth"]).size().to_dict()
report["rows_per_yr_mnth"] = {f"{k[0]}-{k[1]}": int(v) for k, v in report["rows_per_yr_mnth"].items()}

# extreme cnt values
top = df.nlargest(25, "cnt")[["season", "yr", "mnth", "hr", "weekday", "workingday", "weathersit", "temp", "hum", "windspeed", "cnt"]]
report["top25_cnt_rows"] = top.reset_index().to_dict(orient="records")
q = df["cnt"].quantile([0.5, 0.9, 0.99, 0.999]).to_dict()
report["cnt_quantiles"] = {str(k): float(v) for k, v in q.items()}

# duplicates of the feature block (same calendar+weather row repeated)
feat_dup = df.duplicated(subset=[c for c in df.columns if c != "cnt"]).sum()
report["n_duplicate_feature_rows"] = int(feat_dup)

# ---- Figure 1: histograms of every feature and the target -------------------
cols = list(df.columns)
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
for ax, col in zip(axes.ravel(), cols):
    if col in cat_ranges:
        vals = sorted(df[col].unique().tolist())
        counts = df[col].value_counts().reindex(vals).values
        ax.bar([str(v) for v in vals], counts, color="#4878a8")
        ax.set_title(f"{col} (categorical)")
    else:
        ax.hist(df[col].dropna(), bins=50, color="#4878a8")
        ax.set_title(f"{col} (continuous)")
    ax.tick_params(labelsize=8)
for ax in axes.ravel()[len(cols):]:
    ax.axis("off")
fig.suptitle("Distributions of all features and the target (raw data)", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(FIG / "fig01_all_distributions.png", dpi=150)
plt.close(fig)

# ---- Figure 2: target and continuous features over row order (time) ---------
fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
for ax, col in zip(axes, ["cnt", "temp", "atemp", "hum", "windspeed"]):
    ax.plot(df.index, df[col], lw=0.4, color="#333333")
    ax.set_ylabel(col)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("row index (chronological order)")
axes[0].set_title("Target and continuous features vs row index")
fig.tight_layout()
fig.savefig(FIG / "fig02_time_series.png", dpi=150)
plt.close(fig)

# ---- Figure 3: cnt vs continuous features -----------------------------------
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, col in zip(axes, ["temp", "atemp", "hum", "windspeed"]):
    ax.scatter(df[col], df["cnt"], s=3, alpha=0.25, color="#4878a8")
    ax.set_xlabel(col)
    ax.set_ylabel("cnt")
    ax.grid(alpha=0.3)
fig.suptitle("cnt vs continuous weather features (raw data)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG / "fig03_cnt_vs_weather.png", dpi=150)
plt.close(fig)

# ---- Figure 4: cnt by categorical features (boxplots) ------------------------
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]):
    groups = [g["cnt"].values for _, g in df.groupby(col)]
    labels = sorted(df[col].unique().tolist())
    ax.boxplot(groups, tick_labels=[str(v) for v in labels], showfliers=True,
               flierprops=dict(marker=".", markersize=2, alpha=0.4))
    ax.set_title(col)
    ax.grid(alpha=0.3)
fig.suptitle("cnt distribution by categorical feature (raw data)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(FIG / "fig04_cnt_by_category.png", dpi=150)
plt.close(fig)

(METRICS / "eda_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print(json.dumps({k: report[k] for k in ["shape", "missing_per_column", "n_full_duplicates",
                                          "n_duplicate_feature_rows", "hr_matches_row_mod24",
                                          "cnt_quantiles", "validity"]}, indent=2, default=str))
print("\nTop-25 cnt rows:")
print(top.to_string())