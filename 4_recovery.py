"""
Experiment 3: recovery.

Fine-tune each of the 12 compressed models from Experiment 2 for a short time and
measure how much of the lost accuracy comes back.
(1 epoch, the same for every model, to keep the CPU run time reasonable.)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import BASE_LR, CKPT_DIR, RESULTS_DIR, evaluate, load_cifar10, load_json, train

RECOVERY_EPOCHS = 1
out_csv = os.path.join(RESULTS_DIR, "exp3_recovery.csv")

x_train, y_train = load_cifar10("train")
x_test, y_test = load_cifar10("test")
sweep = pd.read_csv(os.path.join(RESULTS_DIR, "exp2_sweep.csv"))
baseline = load_json("baseline.json")

# Resume support: skip runs that are already finished
done = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
finished = {(r["model"], r["method"], r["keep"]) for r in done}

for name in ["resnet18", "deit_tiny"]:
    for method in ["svd", "pca"]:
        for keep in (25, 50, 75):
            if (name, method, keep) in finished:
                continue
            model = torch.load(os.path.join(CKPT_DIR, f"{name}_{method}_{keep}.pt"),
                               weights_only=False)
            before = sweep[(sweep.model == name) & (sweep.method == method) &
                           (sweep.kind == "uniform") & (sweep.level == keep / 100)].test_acc.item()
            # smaller learning rate than the baseline fine-tune: we only want to repair, not retrain
            train(model, x_train, y_train, epochs=RECOVERY_EPOCHS, lr=BASE_LR[name] / 5,
                  tag=f"{name}/{method}/{keep}%")
            after = evaluate(model, x_test, y_test)
            base = baseline[name]["test_acc"]
            done.append({"model": name, "method": method, "keep": keep,
                         "baseline_acc": base, "acc_before": before, "acc_after": after,
                         # share of the lost accuracy that came back (1.0 = fully recovered)
                         "recovered_share": (after - before) / max(base - before, 1e-9)})
            print(done[-1], flush=True)
            pd.DataFrame(done).to_csv(out_csv, index=False)   # save after every run

# ------------------------------------------------------------------ plot ---
df = pd.DataFrame(done)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, name in zip(axes, ["resnet18", "deit_tiny"]):
    for method, colour in [("svd", "tab:red"), ("pca", "tab:green")]:
        d = df[(df.model == name) & (df.method == method)].sort_values("keep")
        # "before" is dashed with hollow squares, "after" is solid with filled circles
        ax.plot(d.keep, d.acc_before * 100, "--", marker="s", mfc="white", ms=7, lw=2,
                color=colour, label=f"{method.upper()} before fine-tuning (dashed)")
        ax.plot(d.keep, d.acc_after * 100, "-", marker="o", ms=7, lw=2,
                color=colour, label=f"{method.upper()} after 1 epoch (solid)")
    ax.axhline(baseline[name]["test_acc"] * 100, color="black", lw=0.8, label="uncompressed")
    ax.set_title(name)
    ax.set_xlabel("% of parameters kept in each compressed layer")
    ax.grid(alpha=0.3)
    ax.tick_params(labelleft=True)   # show the accuracy numbers on both panels
axes[0].set_ylabel("test accuracy (%)")
# one shared legend under both panels; long handles so the dashes are visible
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
           handlelength=4.5, fontsize=10)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(os.path.join(RESULTS_DIR, "exp3_recovery.png"), dpi=130)
