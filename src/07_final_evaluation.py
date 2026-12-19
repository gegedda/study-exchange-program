# -*- coding: utf-8 -*-
"""Step 6: final evaluation on cleaned data with tuned, time-matched models."""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_paths import CLEAN_CSV, FIGURES_EXPLORATORY as FIG, METRICS
tune = json.loads((METRICS / "tuning_results.json").read_text(encoding="utf-8"))
clean = pd.read_csv(CLEAN_CSV)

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

results = {"n_clean": n, "n_train": n_train, "n_test": n - n_train,
           "n_features": int(X_train.shape[1]), "models": {}}
preds = {}
for name, cfg, cls in [("BDT", bdt_cfg, HistGradientBoostingRegressor),
                       ("MLP", mlp_cfg, MLPRegressor)]:
    m = cls(**cfg)
    t0 = time.perf_counter()
    m.fit(X_train, y_train)
    ft = time.perf_counter() - t0
    ptr, pte = m.predict(X_train), m.predict(X_test)
    preds[name] = (ptr, pte)
    results["models"][name] = {
        "hyperparameters": {k: str(v) for k, v in cfg.items()},
        "train_time_s": round(ft, 4),
        "mse_train": round(float(mean_squared_error(y_train, ptr)), 2),
        "mse_test": round(float(mean_squared_error(y_test, pte)), 2),
        "rmse_test": round(float(np.sqrt(mean_squared_error(y_test, pte))), 2),
        "r2_train": round(float(r2_score(y_train, ptr)), 4),
        "r2_test": round(float(r2_score(y_test, pte)), 4),
    }
    if name == "MLP":
        results["models"][name]["n_iter_"] = int(m.n_iter_)

# ---- final pred-vs-actual figures ----
for name in ["BDT", "MLP"]:
    ptr, pte = preds[name]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    for ax, (split, yt, yp) in zip(axes, [("Train", y_train, ptr), ("Test", y_test, pte)]):
        ax.scatter(yt, yp, s=5, alpha=0.35, color="#4878a8", edgecolors="none")
        lim = max(yt.max(), yp.max()) * 1.03
        ax.plot([0, lim], [0, lim], "r--", lw=1.2, label="ideal: y = x")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("actual cnt"); ax.set_ylabel("predicted cnt")
        mse = mean_squared_error(yt, yp)
        ax.set_title(f"{name} (tuned) — {split}\nMSE = {mse:.0f},  R$^2$ = {r2_score(yt, yp):.3f}")
        ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"fig09_{name.lower()}_final_pred_vs_actual.png", dpi=160)
    plt.close(fig)

# ---- combined side-by-side test scatter ----
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
for ax, name in zip(axes, ["BDT", "MLP"]):
    pte = preds[name][1]
    ax.scatter(y_test, pte, s=6, alpha=0.4, color="#55a868", edgecolors="none")
    lim = max(y_test.max(), pte.max()) * 1.03
    ax.plot([0, lim], [0, lim], "r--", lw=1.2)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("actual cnt"); ax.set_title(f"{name} — Test set")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("predicted cnt")
fig.tight_layout()
fig.savefig(FIG / "fig10_final_test_side_by_side.png", dpi=160)
plt.close(fig)

np.savez(METRICS / "final_preds.npz", y_train=y_train, y_test=y_test,
         bdt_train=preds["BDT"][0], bdt_test=preds["BDT"][1],
         mlp_train=preds["MLP"][0], mlp_test=preds["MLP"][1])
(METRICS / "final_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))