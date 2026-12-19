# -*- coding: utf-8 -*-
"""Step 3: baseline BDT vs MLP exactly as the starter notebook; diagnose pred-vs-actual."""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_paths import FIGURES_EXPLORATORY as FIG, METRICS, RAW_CSV

df = pd.read_csv(RAW_CSV)

# ---------- preprocessing exactly as the starter cell ----------
target_column = "cnt"
X = df.drop(columns=[target_column])
y = df[target_column]
categorical_features = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
numeric_features = [c for c in X.columns if c not in categorical_features]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

scaler = StandardScaler()
X_train_numeric = pd.DataFrame(scaler.fit_transform(X_train[numeric_features]),
                               columns=numeric_features, index=X_train.index)
X_test_numeric = pd.DataFrame(scaler.transform(X_test[numeric_features]),
                              columns=numeric_features, index=X_test.index)
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoder.fit(X_train[categorical_features])
enc_names = encoder.get_feature_names_out(categorical_features)
X_train_cat = pd.DataFrame(encoder.transform(X_train[categorical_features]),
                           columns=enc_names, index=X_train.index)
X_test_cat = pd.DataFrame(encoder.transform(X_test[categorical_features]),
                          columns=enc_names, index=X_test.index)
X_train_p = pd.concat([X_train_numeric, X_train_cat], axis=1)
X_test_p = pd.concat([X_test_numeric, X_test_cat], axis=1)

results = {"n_train": int(len(X_train)), "n_test": int(len(X_test)),
           "train_index_range": [int(X_train.index.min()), int(X_train.index.max())],
           "test_index_range": [int(X_test.index.min()), int(X_test.index.max())],
           "n_features_processed": int(X_train_p.shape[1])}

models = {
    "BDT": HistGradientBoostingRegressor(learning_rate=0.02, max_depth=4, max_iter=100,
                                         min_samples_leaf=30, random_state=42),
    "MLP": MLPRegressor(hidden_layer_sizes=(8, 8), activation="relu", alpha=0.0005,
                        batch_size=256, early_stopping=True, learning_rate_init=0.001,
                        max_iter=20, random_state=42, validation_fraction=0.1),
}

preds = {}
for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_train_p, y_train)
    fit_time = time.perf_counter() - t0
    p_tr = model.predict(X_train_p)
    p_te = model.predict(X_test_p)
    preds[name] = {"train": p_tr, "test": p_te}
    results[name] = {
        "fit_time_s": round(fit_time, 4),
        "mse_train": round(float(mean_squared_error(y_train, p_tr)), 2),
        "mse_test": round(float(mean_squared_error(y_test, p_te)), 2),
    }
    if name == "MLP":
        results[name]["n_iter_"] = int(model.n_iter_)
        results[name]["best_validation_score_"] = float(model.best_validation_score_)

# ---------- pred vs actual figures (raw data, baseline) ----------
for name in models:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (split, yt, yp) in zip(axes, [("Train", y_train, preds[name]["train"]),
                                          ("Test", y_test, preds[name]["test"])]):
        ax.scatter(yt, yp, s=4, alpha=0.3, color="#4878a8")
        lim = max(yt.max(), yp.max()) * 1.02
        ax.plot([0, lim], [0, lim], "r--", lw=1, label="y = x")
        ax.set_xlabel("actual cnt")
        ax.set_ylabel("predicted cnt")
        ax.set_title(f"{name} baseline — {split} (MSE={mean_squared_error(yt, yp):.0f})")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"fig05_{name.lower()}_baseline_pred_vs_actual.png", dpi=150)
    plt.close(fig)

# ---------- ratio diagnosis: find ALL x8-corrupted rows ----------
# Use BDT predictions (robust to the ~0.5% gross outliers). Reconstruct full-index preds.
full_pred = pd.Series(index=df.index, dtype=float)
full_pred.loc[y_train.index] = preds["BDT"]["train"]
full_pred.loc[y_test.index] = preds["BDT"]["test"]
ratio = y / full_pred.clip(lower=1.0)

cand = df.index[(ratio > 5) & (ratio < 12) & (y % 8 == 0) & (y >= 80)]
# refine: cnt/8 should sit close to the model prediction (within typical relative error)
refined = []
for i in cand:
    p = full_pred.loc[i]
    if abs(y.loc[i] / 8 - p) <= max(0.35 * p, 25):
        refined.append(int(i))
obvious = df.index[y > 977].tolist()
hidden = sorted(set(refined) - set(obvious))
results["ratio_diagnosis"] = {
    "n_obvious_gt977": len(obvious),
    "n_candidates_ratio_5_12_div8": int(len(cand)),
    "n_refined_total": len(refined),
    "n_hidden_le977": len(hidden),
    "hidden_indices": hidden,
    "hidden_rows": df.loc[hidden].assign(pred=full_pred.loc[hidden].round(1),
                                          ratio=ratio.loc[hidden].round(2)).reset_index().to_dict(orient="records"),
}

# ratio histogram figure
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(np.log10(ratio.clip(0.05, 50)), bins=120, color="#4878a8")
ax.set_xlabel("log10(actual / predicted)  [BDT baseline]")
ax.set_ylabel("count")
ax.set_title("Residual-ratio spectrum: bulk near 1, secondary cluster near 8")
ax.axvline(np.log10(8), color="r", ls="--", lw=1)
ax.text(np.log10(8) + 0.03, ax.get_ylim()[1] * 0.8, "x8 corruption", color="r")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig06_ratio_spectrum.png", dpi=150)
plt.close(fig)

# save everything
np.savez(METRICS / "baseline_preds.npz",
         bdt_train=preds["BDT"]["train"], bdt_test=preds["BDT"]["test"],
         mlp_train=preds["MLP"]["train"], mlp_test=preds["MLP"]["test"],
         y_train=y_train.values, y_test=y_test.values,
         train_idx=y_train.index.values, test_idx=y_test.index.values)
(METRICS / "baseline_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))