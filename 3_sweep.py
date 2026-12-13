"""
Experiment 2: compression sweep.

Compress both models with both methods at 25 / 50 / 75 % parameter retention,
then measure test accuracy, parameter count and file size. No fine-tuning here.
Optional extension: instead of one retention level, give each layer the rank that keeps
90 / 95 / 99 % of its variance.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import (CKPT_DIR, RESULTS_DIR, count_params, evaluate, file_size_mb,
                    load_baseline, load_cifar10, load_json)
from compress import compress_model

x_test, y_test = load_cifar10("test")
baseline = load_json("baseline.json")
rows = []

for name in ["resnet18", "deit_tiny"]:
    model = load_baseline(name)
    stats = torch.load(os.path.join(CKPT_DIR, f"{name}_output_stats.pt"))  # from 2_spectra.py
    base_params = count_params(model)
    settings = [("uniform", keep) for keep in (0.25, 0.50, 0.75)] + \
               [("variance", frac) for frac in (0.90, 0.95, 0.99)]
    for method in ["svd", "pca"]:
        for kind, level in settings:
            if kind == "uniform":
                small, ranks = compress_model(model, name, method, keep=level, stats=stats)
            else:
                small, ranks = compress_model(model, name, method, var_frac=level, stats=stats)
            acc = evaluate(small, x_test, y_test)
            row = {"model": name, "method": method, "kind": kind, "level": level,
                   "test_acc": acc, "baseline_acc": baseline[name]["test_acc"],
                   "acc_drop": baseline[name]["test_acc"] - acc,
                   "params": count_params(small), "params_frac": count_params(small) / base_params,
                   "file_mb": file_size_mb(small), "layers_compressed": len(ranks)}
            rows.append(row)
            print(row, flush=True)
            if kind == "uniform":   # keep these models for the recovery experiment
                torch.save(small, os.path.join(CKPT_DIR, f"{name}_{method}_{int(level * 100)}.pt"))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RESULTS_DIR, "exp2_sweep.csv"), index=False)

# ------------------------------------------------------------------ plot ---
# Accuracy vs share of parameters kept: 4 lines (2 models x 2 methods),
# plus the variance-based points (hollow markers) and the uncompressed baselines (stars)
fig, ax = plt.subplots(figsize=(8, 5.5))
colours = {"resnet18": "tab:blue", "deit_tiny": "tab:orange"}
styles = {"svd": "--", "pca": "-"}
for name in ["resnet18", "deit_tiny"]:
    for method in ["svd", "pca"]:
        d = df[(df.model == name) & (df.method == method) & (df.kind == "uniform")]
        ax.plot(d.params_frac * 100, d.test_acc * 100, styles[method], marker="o",
                color=colours[name], label=f"{name} / {method.upper()}")
        v = df[(df.model == name) & (df.method == method) & (df.kind == "variance")]
        ax.scatter(v.params_frac * 100, v.test_acc * 100, facecolors="none",
                   edgecolors=colours[name], marker="s" if method == "pca" else "^")
    ax.scatter([100], [baseline[name]["test_acc"] * 100], marker="*", s=200, color=colours[name])
# Value labels on the key points: all PCA squares and the four 50% points.
# Each entry is (model, method, kind, level): (x offset, y offset) of the label, in screen points
LABEL_AT = {("resnet18", "pca", "variance", 0.90): (7, 9), ("resnet18", "pca", "variance", 0.95): (-8, 9),
            ("resnet18", "pca", "variance", 0.99): (-6, 11), ("deit_tiny", "pca", "variance", 0.90): (32, -13),
            ("deit_tiny", "pca", "variance", 0.95): (46, -12), ("deit_tiny", "pca", "variance", 0.99): (-4, 10),
            ("resnet18", "pca", "uniform", 0.50): (0, 9), ("deit_tiny", "pca", "uniform", 0.50): (18, -14),
            ("resnet18", "svd", "uniform", 0.50): (-30, 5), ("deit_tiny", "svd", "uniform", 0.50): (0, 9)}
for (name, method, kind, level), offset in LABEL_AT.items():
    r = df[(df.model == name) & (df.method == method) & (df.kind == kind) & (df.level == level)].iloc[0]
    ax.annotate(f"{r.test_acc * 100:.1f}% at {r.params_frac * 100:.0f}%",
                (r.params_frac * 100, r.test_acc * 100), xytext=offset, textcoords="offset points",
                ha="center", fontsize=8, color=colours[name])
ax.text(101, 87, "uncompressed:\n" + "\n".join(f"{n} {baseline[n]['test_acc'] * 100:.1f}%" for n in colours),
        ha="right", va="top", fontsize=8)
ax.set_ylim(top=103)
ax.text(0.01, 0.99, "labels read: accuracy at % of parameters kept", transform=ax.transAxes,
        va="top", fontsize=8, color="dimgrey")
ax.set_xlabel("% of model parameters kept")
ax.set_ylabel("test accuracy (%)")
ax.set_title("Accuracy vs size, before any recovery fine-tuning\n"
             "(stars = uncompressed; hollow = variance-based ranks 90/95/99%)")
for marker, method in [("s", "PCA"), ("^", "SVD")]:   # legend entries for the hollow shapes
    ax.scatter([], [], facecolors="none", edgecolors="grey", marker=marker,
               label=f"variance rule, {method}")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "exp2_accuracy_vs_params.png"), dpi=130)
