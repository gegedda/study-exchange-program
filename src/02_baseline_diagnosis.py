# -*- coding: utf-8 -*-
"""Step 2: deeper diagnostics - calendar consistency, duplicated rows, cnt corruption pattern."""
import json

import numpy as np
import pandas as pd

from project_paths import METRICS, RAW_CSV, ROW_CALENDAR_CSV

df = pd.read_csv(RAW_CSV)

out = {}

# ---- 1. cnt corruption pattern ----------------------------------------------
hi = df[df["cnt"] > 977]
out["n_cnt_gt_977"] = int(len(hi))
out["n_cnt_gt_977_divisible_by_8"] = int((hi["cnt"] % 8 == 0).sum())
out["cnt_gt_977_min"] = int(hi["cnt"].min())
out["cnt_gt_977_over_8_max"] = float((hi["cnt"] / 8).max())
out["cnt_gt_977_over_8_min"] = float((hi["cnt"] / 8).min())
# how many rows in 978..1500 that are NOT divisible by 8 (would be genuine?)
mid = df[(df["cnt"] > 977) & (df["cnt"] <= 1500)]
out["n_cnt_978_1500"] = int(len(mid))
out["cnt_978_1500_values"] = sorted(mid["cnt"].tolist())
# distribution of cnt/8 for corrupted rows vs overall cnt distribution
out["corrupted_rows_index"] = hi.index.tolist()

# ---- 2. duplicates -----------------------------------------------------------
full_dup = df[df.duplicated(keep=False)]
out["full_duplicate_rows"] = full_dup.reset_index().to_dict(orient="records")
feat_dup = df[df.duplicated(subset=[c for c in df.columns if c != "cnt"], keep=False)]
out["feature_duplicate_rows"] = feat_dup.reset_index().to_dict(orient="records")

# ---- 3. calendar reconstruction ----------------------------------------------
# day boundary: hr wraps around (hr <= previous hr)
hr = df["hr"].values
new_day = np.empty(len(df), dtype=bool)
new_day[0] = True
new_day[1:] = hr[1:] <= hr[:-1]
day_id = np.cumsum(new_day) - 1
dates = pd.Series(pd.Timestamp("2011-01-01") + pd.to_timedelta(day_id, unit="D"))
out["n_days_reconstructed"] = int(day_id.max() + 1)
out["first_date"] = str(dates.iloc[0].date())
out["last_date"] = str(dates.iloc[-1].date())

exp_weekday = (dates.dt.dayofweek + 1) % 7  # UCI: 0=Sunday..6=Saturday
exp_mnth = dates.dt.month
exp_yr = dates.dt.year - 2011
# UCI season convention: 1=Jan-Mar, 2=Apr-Jun, 3=Jul-Sep, 4=Oct-Dec
exp_season = (exp_mnth - 1) // 3 + 1

mism = {
    "weekday": df.index[df["weekday"].values != exp_weekday.values].tolist(),
    "mnth": df.index[df["mnth"].values != exp_mnth.values].tolist(),
    "yr": df.index[df["yr"].values != exp_yr.values].tolist(),
    "season": df.index[df["season"].values != exp_season.values].tolist(),
}
out["calendar_mismatch_counts"] = {k: len(v) for k, v in mism.items()}
out["calendar_mismatch_indices"] = {k: v[:60] for k, v in mism.items()}

# workingday consistency: workingday should be 0 on weekends/holidays
wk = df["weekday"].values
hd = df["holiday"].values
wd = df["workingday"].values
exp_wd = ((wk >= 1) & (wk <= 5) & (hd == 0)).astype(int)
bad_wd = df.index[wd != exp_wd].tolist()
out["workingday_inconsistent_count"] = len(bad_wd)
out["workingday_inconsistent_indices"] = bad_wd[:60]

# hours per day histogram
hpd = pd.Series(day_id).value_counts().sort_index()
out["hours_per_day_distribution"] = hpd.value_counts().sort_index().to_dict()

# ---- 4. humidity zeros / temp-atemp relation ---------------------------------
out["n_hum_zero"] = int((df["hum"] == 0).sum())
out["hum_zero_indices"] = df.index[df["hum"] == 0].tolist()[:40]
# linear fit atemp ~ temp on clean bulk
mask = (df["hum"] > 0)
coef = np.polyfit(df.loc[mask, "temp"], df.loc[mask, "atemp"], 1)
resid = df["atemp"] - np.polyval(coef, df["temp"])
out["atemp_temp_fit"] = {"slope": float(coef[0]), "intercept": float(coef[1]),
                          "resid_std": float(resid.std())}
big = df.index[np.abs(resid) > 5 * resid.std()].tolist()
out["atemp_temp_5sigma_outliers"] = big[:60]
out["n_atemp_temp_5sigma"] = len(big)

# ---- 5. where does the hour sequence break? ----------------------------------
# expected: within a day hr increases by 1; count gaps
gap = hr[1:] - hr[:-1]
odd = np.where((gap != 1) & (gap != -23))[0]
out["n_hour_sequence_breaks"] = int(len(odd))
out["hour_break_examples"] = [
    {"row": int(i), "hr_before": int(hr[i]), "hr_after": int(hr[i + 1]),
     "date_before": str(dates.iloc[i].date()), "date_after": str(dates.iloc[i + 1].date())}
    for i in odd[:30]
]

# save reconstruction for later steps
df["_day_id"] = day_id
df["_date"] = dates
df[["_day_id", "_date"]].to_csv(ROW_CALENDAR_CSV, index=True)

(METRICS / "diagnostics.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
print(json.dumps(out, indent=2, default=str)[:9000])