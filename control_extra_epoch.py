"""
Control for Experiment 3: give the UNCOMPRESSED baselines the same extra epoch that
the compressed models got (same train function, same learning rate = baseline / 5),
and see how much accuracy that alone adds.

Uses the baselines retrained on this laptop, not the original cloud ones.
"""
import torch

import common

torch.set_num_threads(8)

x_train, y_train = common.load_cifar10("train")
x_test, y_test = common.load_cifar10("test")
results = {}

for name in ["deit_tiny", "resnet18"]:  # the faster one first
    model = common.load_baseline(name)
    before = common.evaluate(model, x_test, y_test)
    common.train(model, x_train, y_train, epochs=1, lr=common.BASE_LR[name] / 5, tag=name)
    after = common.evaluate(model, x_test, y_test)
    results[name] = {"acc_before": before, "acc_after": after, "gain_points": (after - before) * 100}
    print("CONTROL", name, results[name], flush=True)
    common.save_json(results, "control_extra_epoch.json")
