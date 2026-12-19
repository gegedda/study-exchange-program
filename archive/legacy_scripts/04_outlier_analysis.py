# -*- coding: utf-8 -*-
"""Step 4: robust outlier identification. Fit a strong BDT without the 94 obvious x8 rows,
then use the residual-ratio spectrum + divisibility-by-8 statistics to find hidden corruption."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(r"C:\Users\DELL\Desktop\交换课程项目")
WORK = BASE / "FinalProject_work"
FIG = WORK / "figures"
df = pd.read_csv(BASE / "FinalProject_data" / "FinalProject_data.csv")

obvious = df.index[df["cnt"] > 977]
clean_mask = df["cnt"] <= 977

cat = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
num = ["temp", "atemp", "hum", "windspeed"]

def preprocess(frame):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    sc = StandardScaler()
    A = np.hstack([sc.fit_transform(frame[num]), enc.fit_transform(frame[cat])])
    return A

X_all = preprocess(df)
model = HistGradientBoostingRegressor(learning_rate=0.08, max_iter=400, max_depth=None,
                                      min_samples_leaf=20, l2_regularization=1.0,
                                      random_state=42)
model.fit(X_all[clean_mask.values], df.loc[clean_mask, "cnt"])
pred = pd.Series(model.predict(X_all), index=df.index)
ratio = df["cnt"] / pred.clip(lower=1.0)

out = {}
tail = df.index[(ratio > 4) & clean_mask]
rows = []
for i in tail:
    rows.append({"index": int(i), "cnt": int(df.loc[i, "cnt"]), "pred": round(float(pred[i]), 1),
                 "ratio": round(float(ratio[i]), 2), "div8": bool(df.loc[i, "cnt"] % 8 == 0),
                 "hr": int(df.loc[i, "hr"]), "weathersit": int(df.loc[i, "weathersit"]),
                 "cnt_over_8": df.loc[i, "cnt"] / 8})
out["n_tail_ratio_gt4"] = int(len(tail))
out["tail_div8_fraction"] = float(np.mean([r["div8"] for r in rows])) if rows else None
out["tail_rows"] = rows

# baseline divisibility rate among clean bulk
bulk = df.loc[clean_mask & (df["cnt"] >= 80), "cnt"]
out["bulk_div8_rate_cnt_ge80"] = float((bulk % 8 == 0).mean())
out["bulk_n"] = int(len(bulk))

# low-ratio tail (downward corruption check)
low = df.index[(ratio < 0.2) & (df["cnt"] > 50)]
out["n_low_ratio_lt02_cnt_gt50"] = int(len(low))

# ratio spectrum figure (clean-masked rows only)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
lr = np.log10(ratio[clean_mask].clip(0.05, 50))
axes[0].hist(lr, bins=140, color="#4878a8")
axes[0].axvline(np.log10(8), color="r", ls="--", lw=1)
axes[0].set_xlabel("log10(actual / robust prediction)")
axes[0].set_ylabel("count")
axes[0].set_title("Ratio spectrum (94 obvious outliers excluded)")
axes[0].grid(alpha=0.3)
# zoom on the x8 region, split by divisibility
m8 = clean_mask & (df["cnt"] % 8 == 0)
mn8 = clean_mask & (df["cnt"] % 8 != 0)
axes[1].hist(np.log10(ratio[m8].clip(2, 20)), bins=80, alpha=0.6, label="cnt divisible by 8", color="#c44e52")
axes[1].hist(np.log10(ratio[mn8].clip(2, 20)), bins=80, alpha=0.6, label="cnt not divisible by 8", color="#4878a8")
axes[1].axvline(np.log10(8), color="k", ls="--", lw=1)
axes[1].set_xlabel("log10(actual / robust prediction), zoom [2,20]")
axes[1].set_title("Zoom: corruption cluster separates by divisibility")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig07_robust_ratio_spectrum.png", dpi=150)
plt.close(fig)

(WORK / "outlier_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))