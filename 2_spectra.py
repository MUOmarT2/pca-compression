"""
Experiment 1: singular value spectra.

For every compressed layer we look at two "spectra":
  * the singular values of its WEIGHT matrix (what weight SVD sees), and
  * the eigenvalues of its OUTPUT covariance on 500 training images (what activation PCA sees).
A spectrum that falls quickly means a few directions carry most of the layer -> compresses well.
This script also saves the output statistics, so the later experiments can reuse them.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import CKPT_DIR, N_CALIB, RESULTS_DIR, load_baseline, load_cifar10, preprocess
from compress import (collect_output_stats, rank_for_retention, rank_for_variance,
                      target_layers, variance_spectrum, weight_matrix)

x_train, _ = load_cifar10("train")
calib = x_train[:N_CALIB]          # the 500 calibration images for activation PCA
LABELS = {"resnet18": "ResNet-18 (CNN)", "deit_tiny": "DeiT-Tiny (ViT)"}

rows, curves = [], {}
for name in ["resnet18", "deit_tiny"]:
    model = load_baseline(name)
    layers = target_layers(model, name)
    stats = collect_output_stats(model, [n for n, _ in layers], calib, preprocess)
    torch.save(stats, os.path.join(CKPT_DIR, f"{name}_output_stats.pt"))  # reused by exp 2-4

    for depth, (lname, layer) in enumerate(layers):
        m, n = weight_matrix(layer).shape
        sv = torch.linalg.svdvals(weight_matrix(layer).double())     # singular values, sorted
        energy = sv ** 2 / (sv ** 2).sum()                            # share of each direction
        out_var = variance_spectrum(layer, "pca", stats[lname])       # output eigenvalues
        row = {"model": name, "layer": lname, "depth": depth / (len(layers) - 1),
               "m": m, "n": n, "max_rank": min(m, n),
               # how many directions (as a share of the max rank) are needed for 90% of the energy.
        # The outputs of a layer can never use more than min(m, n) directions, so we divide by that.
               "weight_rank90_frac": rank_for_variance(sv ** 2, 0.90) / min(m, n),
               "output_rank90_frac": rank_for_variance(out_var, 0.90) / min(m, n)}
        for keep in (0.25, 0.50, 0.75):
            k = rank_for_retention(m, n, keep)
            row[f"k_{int(keep * 100)}"] = k
            row[f"weight_energy_kept_{int(keep * 100)}"] = energy[:k].sum().item()
            row[f"output_var_kept_{int(keep * 100)}"] = (out_var[:k].sum() / out_var.sum()).item()
        rows.append(row)
        curves[(name, lname)] = (sv / sv[0], torch.cumsum(energy, 0), row["depth"])

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RESULTS_DIR, "exp1_spectra.csv"), index=False)

# ------------------------------------------------------------------ plots ---
# Figure 1: normalised singular values and cumulative energy, one line per layer,
# coloured from early (light) to late (dark) layers
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for col, name in enumerate(["resnet18", "deit_tiny"]):
    for (mname, lname), (norm_sv, cum, depth) in curves.items():
        if mname != name:
            continue
        x = torch.arange(1, len(norm_sv) + 1) / len(norm_sv)   # index as a share of max rank
        colour = plt.cm.viridis(depth)
        axes[0, col].plot(x, norm_sv, color=colour, lw=0.8)
        axes[1, col].plot(x, cum, color=colour, lw=0.8)
    axes[0, col].set_yscale("log")
    axes[0, col].set_title(f"{LABELS[name]}: singular values / largest")
    axes[1, col].set_title(f"{LABELS[name]}: cumulative energy")
    axes[1, col].set_xlabel("direction index / maximum rank")
    axes[1, col].axhline(0.9, color="grey", ls="--", lw=0.8)
fig.text(0.5, 0.005, "colour = depth (dark purple = early layers, yellow = late layers)", ha="center")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "exp1_spectra.png"), dpi=130)

# Figure 2: one number per layer, along the depth of each network
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for name, marker in [("resnet18", "o"), ("deit_tiny", "s")]:
    d = df[df.model == name]
    axes[0].plot(d.depth, d.weight_rank90_frac, marker=marker, label=LABELS[name])
    axes[1].plot(d.depth, d.output_rank90_frac, marker=marker, label=LABELS[name])
axes[0].set_title("Weights: share of directions needed for 90% energy")
axes[1].set_title("Outputs: share of directions needed for 90% variance")
for ax in axes:
    ax.set_xlabel("relative depth (0 = first layer, 1 = last)")
    ax.set_ylim(0, 1)
    ax.tick_params(labelleft=True)   # sharey hides the right panel's numbers otherwise
    ax.legend()
axes[0].set_ylabel("lower = more redundant")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "exp1_rank90_by_depth.png"), dpi=130)

summary = df.groupby("model")[["weight_rank90_frac", "output_rank90_frac",
                               "weight_energy_kept_50", "output_var_kept_50"]].mean()
summary.to_csv(os.path.join(RESULTS_DIR, "exp1_summary.csv"))
print(summary)
