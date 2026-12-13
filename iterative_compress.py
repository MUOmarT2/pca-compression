"""
Iterative activation-PCA compression for DeiT-Tiny:
    compress a bit -> fine-tune -> measure PCA on the NEW model -> compress more -> ...
and stop once accuracy after fine-tuning falls below TARGET.

A layer that is already two thin layers is first multiplied back into one matrix
(exactly the same function), then cut again with a smaller k.

Note: the stop decision uses the test set, so the last accuracies are slightly optimistic.
Finished rounds are kept, so an interrupted run continues where it stopped.
"""
import copy
import json
import os

import torch
import torch.nn as nn

import common
from compress import (collect_output_stats, compress_layer, rank_for_retention,
                      saves_params, target_layers, weight_matrix)

NAME = "deit_tiny"
KEEPS = [0.50, 0.35, 0.25, 0.18, 0.12]  # share of each layer's ORIGINAL weights, one per round
EPOCHS = 2                              # fine-tuning epochs per round
TARGET = 0.90

torch.set_num_threads(int(os.environ.get("THREADS", 8)))
OUT_DIR = os.path.join(common.CKPT_DIR, "iterative")
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS = f"iterative_{NAME}.json"


def merge(layer):
    """Two thin linear layers (B then A) -> one layer computing exactly the same thing."""
    if isinstance(layer, nn.Linear):
        return layer
    first, second = layer
    one = nn.Linear(first.in_features, second.out_features, bias=True)
    one.weight.data = (second.weight @ first.weight).detach()
    one.bias.data = second.bias.detach().clone()
    return one


def layer_names(original):
    return [(n, weight_matrix(m).shape) for n, m in target_layers(original, NAME)]


@torch.no_grad()
def compress_round(model, shapes, keep, calib):
    """Return a copy of `model` with every target layer cut to the rank for `keep`."""
    names = [n for n, _ in shapes]
    stats = collect_output_stats(model, names, calib, common.preprocess)  # from the CURRENT model
    small = copy.deepcopy(model)
    for lname, (m, n) in shapes:
        k = rank_for_retention(m, n, keep)
        if saves_params(m, n, k):
            small.set_submodule(lname, merge(small.get_submodule(lname)))
            compress_layer(small, lname, "pca", k, stats)
    return small.eval()


def main():
    x_train, y_train = common.load_cifar10("train")
    x_test, y_test = common.load_cifar10("test")
    model = common.load_baseline(NAME)
    shapes = layer_names(model)
    base_params = common.count_params(model)

    path = os.path.join(common.RESULTS_DIR, RESULTS)
    rows = common.load_json(RESULTS) if os.path.exists(path) else []
    if not rows:
        rows = [{"round": 0, "keep": 1.0, "params": base_params, "params_frac": 1.0,
                 "acc_after": common.evaluate(model, x_test, y_test)}]
    elif rows[-1]["round"] > 0:
        model = torch.load(os.path.join(OUT_DIR, f"{NAME}_round{rows[-1]['round']}.pt"),
                           weights_only=False)
    print("START", rows[-1], flush=True)

    for i, keep in enumerate(KEEPS, start=1):
        if i <= rows[-1]["round"]:
            continue
        if rows[-1]["acc_after"] < TARGET:
            break
        model = compress_round(model, shapes, keep, x_train[:common.N_CALIB])
        before = common.evaluate(model, x_test, y_test)
        print(f"ROUND {i} keep {keep}: after PCA cut {before:.4f}", flush=True)
        common.train(model, x_train, y_train, epochs=EPOCHS, lr=common.BASE_LR[NAME] / 5,
                     tag=f"round{i}")
        after = common.evaluate(model, x_test, y_test)
        params = common.count_params(model)
        torch.save(model, os.path.join(OUT_DIR, f"{NAME}_round{i}.pt"))
        rows.append({"round": i, "keep": keep, "params": params,
                     "params_frac": params / base_params, "acc_before": before, "acc_after": after})
        common.save_json(rows, RESULTS)
        print("RESULT", json.dumps(rows[-1]), flush=True)

    good = [r for r in rows if r["acc_after"] >= TARGET]
    print("BEST", json.dumps(good[-1]) if good else "none", flush=True)


if __name__ == "__main__":
    main()
