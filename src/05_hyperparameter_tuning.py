# -*- coding: utf-8 -*-
"""Step 5: clean data, tune BDT & MLP on a chronological validation carve-out,
then match training times by scaling BDT max_iter to the MLP fit time."""
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_paths import CLEAN_CSV, METRICS, RAW_CSV, REMOVED_CSV

df = pd.read_csv(RAW_CSV)

# ---- cleaning: 135 x8-corrupted + 2 exact-duplicate (second occurrence) ----
corrupt = pd.read_csv(REMOVED_CSV)["removed_index"].tolist()
dup_second = df.index[df.duplicated(keep="first")].tolist()
remove = sorted(set(corrupt) | set(dup_second))
clean = df.drop(index=remove).reset_index(drop=True)
clean.to_csv(CLEAN_CSV, index=False)

cat = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
num = ["temp", "atemp", "hum", "windspeed"]
y = clean["cnt"].values
n = len(clean)
n_train = int(n * 0.8)
# chronological split
tr_idx = np.arange(n_train)
te_idx = np.arange(n_train, n)
# validation carve-out: last 12.5% of the training block
n_val = int(n_train * 0.125)
sub_idx = np.arange(n_train - n_val)
val_idx = np.arange(n_train - n_val, n_train)

scaler = StandardScaler().fit(clean.iloc[sub_idx][num])
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(clean.iloc[sub_idx][cat])

def make_X(idx):
    block = clean.iloc[idx]
    return np.hstack([scaler.transform(block[num]), encoder.transform(block[cat])])

X_sub, X_val, X_train, X_test = make_X(sub_idx), make_X(val_idx), make_X(tr_idx), make_X(te_idx)
y_sub, y_val, y_train, y_test = y[sub_idx], y[val_idx], y[tr_idx], y[te_idx]

def fit_time(model, X, yy):
    t0 = time.perf_counter()
    model.fit(X, yy)
    return time.perf_counter() - t0

# ---- MLP grid ----
mlp_grid = []
for hls, alpha, lr in itertools.product(
        [(64, 64), (128, 64), (128, 128), (256, 128)],
        [1e-4, 1e-3, 1e-2],
        [0.001, 0.003]):
    mlp_grid.append(dict(hidden_layer_sizes=hls, alpha=alpha, learning_rate_init=lr,
                         activation="relu", batch_size=256, early_stopping=True,
                         max_iter=200, validation_fraction=0.1, n_iter_no_change=15,
                         random_state=42))
mlp_results = []
for cfg in mlp_grid:
    m = MLPRegressor(**cfg)
    t = fit_time(m, X_sub, y_sub)
    vmse = mean_squared_error(y_val, m.predict(X_val))
    mlp_results.append({**{k: str(v) for k, v in cfg.items()}, "val_mse": round(vmse, 1),
                        "sub_time": round(t, 3), "n_iter": int(m.n_iter_)})
mlp_results.sort(key=lambda r: r["val_mse"])
best_rec = mlp_results[0]
best_mlp_cfg = dict(hidden_layer_sizes=eval(best_rec["hidden_layer_sizes"]),
                    alpha=float(best_rec["alpha"]), learning_rate_init=float(best_rec["learning_rate_init"]),
                    activation="relu", batch_size=256, early_stopping=True, max_iter=200,
                    validation_fraction=0.1, n_iter_no_change=15, random_state=42)

# ---- BDT grid (moderate max_iter for selection) ----
bdt_grid = []
for lr, depth, leaf, l2 in itertools.product([0.05, 0.08, 0.1], [None, 6, 8], [20, 30], [0.0, 1.0]):
    bdt_grid.append(dict(learning_rate=lr, max_depth=depth, min_samples_leaf=leaf,
                         l2_regularization=l2, max_iter=300, random_state=42))
bdt_results = []
for cfg in bdt_grid:
    m = HistGradientBoostingRegressor(**cfg)
    t = fit_time(m, X_sub, y_sub)
    vmse = mean_squared_error(y_val, m.predict(X_val))
    bdt_results.append({**{k: str(v) for k, v in cfg.items()}, "val_mse": round(vmse, 1),
                        "sub_time": round(t, 3)})
bdt_results.sort(key=lambda r: r["val_mse"])
br = bdt_results[0]
best_bdt_cfg = dict(learning_rate=float(br["learning_rate"]),
                    max_depth=None if br["max_depth"] == "None" else int(br["max_depth"]),
                    min_samples_leaf=int(br["min_samples_leaf"]),
                    l2_regularization=float(br["l2_regularization"]), max_iter=300, random_state=42)

# ---- time matching: measure MLP full-train time, scale BDT max_iter ----
mlp_full = MLPRegressor(**best_mlp_cfg)
t_mlp = fit_time(mlp_full, X_train, y_train)
mlp_val = mean_squared_error(y_val, MLPRegressor(**best_mlp_cfg).fit(X_sub, y_sub).predict(X_val))

probe = HistGradientBoostingRegressor(**{**best_bdt_cfg, "max_iter": 200})
t_probe = fit_time(probe, X_train, y_train)
per_iter = t_probe / 200.0
target_iter = int(round(t_mlp / per_iter))
target_iter = max(150, min(target_iter, 2000))
bdt_full_cfg = {**best_bdt_cfg, "max_iter": target_iter}
bdt_full = HistGradientBoostingRegressor(**bdt_full_cfg)
t_bdt = fit_time(bdt_full, X_train, y_train)

summary = {
    "n_clean": n, "n_removed": len(remove), "n_train": n_train, "n_test": n - n_train,
    "n_sub": len(sub_idx), "n_val": n_val,
    "best_mlp_cfg": {k: str(v) for k, v in best_mlp_cfg.items()},
    "mlp_full_train_time_s": round(t_mlp, 4),
    "best_bdt_cfg_before_match": {k: str(v) for k, v in best_bdt_cfg.items()},
    "bdt_per_iter_s": round(per_iter, 5),
    "bdt_matched_max_iter": target_iter,
    "bdt_full_train_time_s": round(t_bdt, 4),
    "time_ratio_bdt_over_mlp": round(t_bdt / t_mlp, 3),
    "mlp_top5": mlp_results[:5],
    "bdt_top5": bdt_results[:5],
}
(METRICS / "tuning_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))