"""
Experiment 4: layer sensitivity.

Compress ONE layer at a time (everything else untouched) and record the accuracy drop.
The heatmap shows where in each network the redundancy sits.
Uses 2,000 test images per measurement to keep the run time reasonable on CPU.
"""
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import CKPT_DIR, N_SENS, RESULTS_DIR, evaluate, load_baseline, load_cifar10
from compress import compress_layer, rank_for_retention, target_layers, weight_matrix

x_test, y_test = load_cifar10("test")
out_csv = os.path.join(RESULTS_DIR, "exp4_sensitivity.csv")
rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
finished = {(r["model"], r["layer"], r["method"], r["keep"]) for r in rows}

for name in ["resnet18", "deit_tiny"]:
    model = load_baseline(name)
    stats = torch.load(os.path.join(CKPT_DIR, f"{name}_output_stats.pt"))
    base_acc = evaluate(model, x_test, y_test, n=N_SENS)
    for lname, layer in target_layers(model, name):
        m, n = weight_matrix(layer).shape
        for method in ["svd", "pca"]:
            for keep in (25, 50, 75):
                if (name, lname, method, keep) in finished:
                    continue
                single = copy.deepcopy(model)            # fresh copy: only this layer changes
                compress_layer(single, lname, method, rank_for_retention(m, n, keep / 100), stats)
                acc = evaluate(single, x_test, y_test, n=N_SENS)
                rows.append({"model": name, "layer": lname, "params": m * n, "method": method,
                             "keep": keep, "base_acc": base_acc, "acc": acc,
                             "acc_drop": base_acc - acc})
        print(name, lname, "done", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)   # save after every layer

# --------------------------------------------------------------- heatmaps ---
df = pd.DataFrame(rows)
for name in ["resnet18", "deit_tiny"]:
    d = df[df.model == name]
    layer_order = [l for l in dict.fromkeys(d.layer)]                    # keeps network order
    cols = [(meth, k) for meth in ("svd", "pca") for k in (25, 50, 75)]
    grid = np.array([[d[(d.layer == l) & (d.method == meth) & (d.keep == k)].acc_drop.item() * 100
                      for meth, k in cols] for l in layer_order])
    height = max(5, 0.22 * len(layer_order))
    fig, ax = plt.subplots(figsize=(7, height))
    im = ax.imshow(grid, cmap="Reds", aspect="auto", vmin=0, vmax=max(grid.max(), 1))
    ax.set_xticks(range(len(cols)), [f"{m.upper()}\n{k}%" for m, k in cols])
    ax.set_yticks(range(len(layer_order)),
                  [f"{l}  ({d[d.layer == l].params.iloc[0] / 1e6:.2f}M)" for l in layer_order],
                  fontsize=7)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="accuracy drop (percentage points)")
    ax.set_title(f"{name}: accuracy drop when only this layer is compressed\n"
                 "(rows = layers in network order, with their parameter count)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"exp4_sensitivity_{name}.png"), dpi=130)
