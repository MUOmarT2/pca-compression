"""
Fair comparison for iterative_compress.py: cut DeiT-Tiny straight to round 2's size in ONE step,
then give it the same training as two rounds (2 x 2 epochs, same learning-rate schedule).
The only difference from the loop is the intermediate cut.
"""
import iterative_compress as it
import torch

KEEP = 0.35

x_train, y_train = it.common.load_cifar10("train")
x_test, y_test = it.common.load_cifar10("test")
model = it.common.load_baseline(it.NAME)
base_params = it.common.count_params(model)

model = it.compress_round(model, it.layer_names(model), KEEP, x_train[:it.common.N_CALIB])
result = {"keep": KEEP, "params": it.common.count_params(model),
          "params_frac": it.common.count_params(model) / base_params,
          "acc_after_cut": it.common.evaluate(model, x_test, y_test)}
print("CUT", result, flush=True)

for block in (1, 2):
    it.common.train(model, x_train, y_train, epochs=it.EPOCHS, lr=it.common.BASE_LR[it.NAME] / 5,
                    tag=f"block{block}")
    result[f"acc_after_{block * it.EPOCHS}_epochs"] = it.common.evaluate(model, x_test, y_test)
    print("RESULT", result, flush=True)
    it.common.save_json(result, "one_step_deit_tiny.json")
torch.save(model, f"{it.OUT_DIR}/{it.NAME}_one_step.pt")
