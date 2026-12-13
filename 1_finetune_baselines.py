"""
Step 1: fine-tune both ImageNet-pretrained models on CIFAR-10.
Those models are pre-trained on ImageNet; we replace their classification head with one with
10 outputs (CIFAR-10 having 10 classes) and fine-tune on CIFAR-10 (2 epochs only)
The results are the baseline accuracy for later comparison.
"""
import os
import time

import torch

from common import (CKPT_DIR, BASE_LR, count_params, create_model, evaluate, file_size_mb,
                    load_cifar10, save_json, train)

EPOCHS = 2

x_train, y_train = load_cifar10("train")
x_test, y_test = load_cifar10("test")
results = {}

for name in ["resnet18", "deit_tiny"]:
    model = create_model(name, pretrained=True)        # new 10-class head, random at first
    start = time.time()
    train(model, x_train, y_train, epochs=EPOCHS, lr=BASE_LR[name], tag=name)
    minutes = (time.time() - start) / 60
    acc = evaluate(model, x_test, y_test)               # all 10,000 test images
    torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{name}_baseline.pt"))
    results[name] = {"test_acc": acc, "params": count_params(model),
                     "file_mb": file_size_mb(model), "train_minutes": minutes, "epochs": EPOCHS}
    print(name, results[name], flush=True)

save_json(results, "baseline.json")
