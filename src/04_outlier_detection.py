# -*- coding: utf-8 -*-
"""Step 4b: focused, statistically-validated x8-corruption detector.
Avoids the small-count ratio artifact by requiring cnt>=120 and a plausibility band on cnt/8."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_paths import FIGURES_EXPLORATORY as FIG, METRICS, RAW_CSV, REMOVED_CSV
df = pd.read_csv(RAW_CSV)

cat = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
num = ["temp", "atemp", "hum", "windspeed"]
enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
sc = StandardScaler()
X_all = np.hstack([sc.fit_transform(df[num]), enc.fit_transform(df[cat])])

obvious = df.index[df["cnt"] > 977]
clean = df["cnt"] <= 977
model = HistGradientBoostingRegressor(learning_rate=0.08, max_iter=400, max_depth=None,
                                      min_samples_leaf=20, l2_regularization=1.0, random_state=42)
model.fit(X_all[clean.values], df.loc[clean, "cnt"])
pred = pd.Series(model.predict(X_all), index=df.index)
p = pred.clip(lower=1.0)
ratio = df["cnt"] / p

# --- statistical enrichment test in the high-count, high-ratio region ---
region = clean & (df["cnt"] >= 120) & (ratio > 3.5)
n_region = int(region.sum())
n_div8_region = int((df.loc[region, "cnt"] % 8 == 0).sum())
bulk_rate = float((df.loc[clean & (df["cnt"] >= 120), "cnt"] % 8 == 0).mean())

# --- detector ---
flag = (df["cnt"] % 8 == 0) & (df["cnt"] >= 120) & (ratio > 3.5) & \
       (df["cnt"] / 8 >= 0.4 * p) & (df["cnt"] / 8 <= 2.2 * p + 10)
hidden = df.index[flag & clean]
removed = sorted(set(obvious.tolist()) | set(hidden.tolist()))

out = {
    "n_obvious": int(len(obvious)),
    "high_count_high_ratio_region_n": n_region,
    "region_div8_count": n_div8_region,
    "region_div8_fraction": round(n_div8_region / max(n_region, 1), 4),
    "bulk_div8_rate_cnt_ge120": round(bulk_rate, 4),
    "n_hidden_flagged": int(len(hidden)),
    "n_removed_total_cnt": len(removed),
    "hidden_rows": df.loc[hidden].assign(pred=pred.loc[hidden].round(1),
                                          ratio=ratio.loc[hidden].round(2),
                                          cnt_over_8=(df.loc[hidden, "cnt"] / 8)).reset_index().to_dict(orient="records"),
    "non_div8_high_ratio_retained": df.index[clean & (df["cnt"] >= 120) & (ratio > 3.5) & (df["cnt"] % 8 != 0)].tolist(),
}

# --- validation: ratio spectrum before/after removal, high-count rows only ---
hc = df["cnt"] >= 120
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
axes[0].hist(np.log10(ratio[hc & clean].clip(0.2, 20)), bins=90, color="#4878a8")
axes[0].axvline(np.log10(8), color="r", ls="--", lw=1)
axes[0].set_title("Before removal (cnt>=120, excl. 94 obvious)")
axes[0].set_xlabel("log10(actual / robust prediction)")
keep = ~df.index.isin(removed)
axes[1].hist(np.log10(ratio[hc & keep].clip(0.2, 20)), bins=90, color="#55a868")
axes[1].axvline(np.log10(8), color="r", ls="--", lw=1)
axes[1].set_title("After removal")
axes[1].set_xlabel("log10(actual / robust prediction)")
for ax in axes:
    ax.grid(alpha=0.3)
axes[0].set_ylabel("count")
fig.tight_layout()
fig.savefig(FIG / "fig08_removal_validation.png", dpi=150)
plt.close(fig)

# save removal mask
pd.Series(removed, name="removed_index").to_csv(REMOVED_CSV, index=False)
(METRICS / "detector_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "hidden_rows"}, indent=2))
print("\nHidden flagged rows (cnt>=120):")
print(df.loc[hidden, ["mnth", "hr", "weekday", "weathersit", "cnt"]].assign(
    pred=pred.loc[hidden].round(1), ratio=ratio.loc[hidden].round(2),
    cnt_over_8=df.loc[hidden, "cnt"] / 8).to_string())