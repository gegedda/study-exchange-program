# -*- coding: utf-8 -*-
"""Step 5b: calibrate a fair, matched training-time budget.
Pick an MLP config near-best validation MSE but faster; set BDT max_iter to the same wall-clock."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_paths import CLEAN_CSV, METRICS
clean = pd.read_csv(CLEAN_CSV)
cat = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
num = ["temp", "atemp", "hum", "windspeed"]
y = clean["cnt"].values
n = len(clean); n_train = int(n * 0.8)
n_val = int(n_train * 0.125)
sub = np.arange(n_train - n_val); val = np.arange(n_train - n_val, n_train); tr = np.arange(n_train)
scaler = StandardScaler().fit(clean.iloc[sub][num])
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(clean.iloc[sub][cat])
def make_X(idx):
    b = clean.iloc[idx]
    return np.hstack([scaler.transform(b[num]), encoder.transform(b[cat])])
X_sub, X_val, X_train = make_X(sub), make_X(val), make_X(tr)
y_sub, y_val, y_train = y[sub], y[val], y[tr]

def timed_fit(cls, cfg, X, yy):
    m = cls(**cfg); t0 = time.perf_counter(); m.fit(X, yy)
    return m, time.perf_counter() - t0

# --- candidate MLP configs (near-best accuracy, varying cost) ---
cands = [
    dict(hidden_layer_sizes=(64, 64), alpha=0.001, learning_rate_init=0.003),
    dict(hidden_layer_sizes=(96, 64), alpha=0.001, learning_rate_init=0.003),
    dict(hidden_layer_sizes=(128, 64), alpha=0.001, learning_rate_init=0.003),
    dict(hidden_layer_sizes=(64, 64), alpha=0.001, learning_rate_init=0.001),
]
common = dict(activation="relu", batch_size=256, early_stopping=True, max_iter=200,
              validation_fraction=0.1, n_iter_no_change=15, random_state=42)
rows = []
for c in cands:
    cfg = {**common, **c}
    mv, tv = timed_fit(MLPRegressor, cfg, X_sub, y_sub)
    vmse = mean_squared_error(y_val, mv.predict(X_val))
    mf, tf = timed_fit(MLPRegressor, cfg, X_train, y_train)
    rows.append({"hls": str(c["hidden_layer_sizes"]), "lr": c["learning_rate_init"],
                 "alpha": c["alpha"], "val_mse": round(vmse, 1),
                 "full_time": round(tf, 3), "n_iter": int(mf.n_iter_), "cfg": cfg})
    print(rows[-1]["hls"], rows[-1]["lr"], "val", rows[-1]["val_mse"], "time", rows[-1]["full_time"])

# choose: best val_mse among those within 6% of the best, tie-break by time
best_val = min(r["val_mse"] for r in rows)
eligible = [r for r in rows if r["val_mse"] <= 1.06 * best_val]
chosen = min(eligible, key=lambda r: (r["val_mse"], r["full_time"]))
T = chosen["full_time"]

# --- calibrate BDT to time T: small lr + many iters keeps statistical budget near optimum ---
# optimal boosting budget lr*iters ~ 35 (from grid: 0.1*300). Disable early stopping so
# max_iter fully controls wall-clock; per-iter cost is ~constant.
bdt_probe = dict(learning_rate=0.03, max_depth=6, min_samples_leaf=20,
                 l2_regularization=1.0, random_state=42, early_stopping=False)
probe, tp = timed_fit(HistGradientBoostingRegressor, {**bdt_probe, "max_iter": 500}, X_train, y_train)
per_iter = tp / 500.0
iters = int(round(T / per_iter))
iters = max(300, min(iters, 12000))
lr = round(35.0 / iters, 5)
bdt_base = dict(learning_rate=lr, max_depth=6, min_samples_leaf=20,
                l2_regularization=1.0, random_state=42, early_stopping=False)
bdt_cfg = {**bdt_base, "max_iter": iters}
mb, tb = timed_fit(HistGradientBoostingRegressor, bdt_cfg, X_train, y_train)
for _ in range(4):
    if abs(tb - T) / T <= 0.05:
        break
    iters = int(round(iters * T / tb))
    lr = round(35.0 / iters, 5)
    bdt_base = {**bdt_base, "learning_rate": lr}
    bdt_cfg = {**bdt_base, "max_iter": iters}
    mb, tb = timed_fit(HistGradientBoostingRegressor, bdt_cfg, X_train, y_train)
bdt_val = mean_squared_error(y_val, HistGradientBoostingRegressor(**bdt_cfg).fit(X_sub, y_sub).predict(X_val))

tune = json.loads((METRICS / "tuning_results.json").read_text(encoding="utf-8"))
tune["best_mlp_cfg"] = {k: str(v) for k, v in chosen["cfg"].items()}
tune["mlp_full_train_time_s"] = round(T, 4)
tune["best_bdt_cfg_before_match"] = {k: str(v) for k, v in bdt_base.items()}
tune["bdt_matched_max_iter"] = iters
tune["bdt_full_train_time_s"] = round(tb, 4)
tune["time_ratio_bdt_over_mlp"] = round(tb / T, 3)
tune["matched_bdt_val_mse"] = round(bdt_val, 1)
tune["matched_mlp_val_mse"] = chosen["val_mse"]
tune["mlp_candidates"] = [{k: v for k, v in r.items() if k != "cfg"} for r in rows]
(METRICS / "tuning_results.json").write_text(json.dumps(tune, indent=2), encoding="utf-8")
print("\nCHOSEN MLP:", chosen["hls"], chosen["lr"], "val", chosen["val_mse"], "time", T)
print("BDT matched iters", iters, "time", round(tb, 3), "val", round(bdt_val, 1),
      "ratio", round(tb / T, 3))