# Low-rank compression of a CNN and a Vision Transformer

We compress **ResNet-18** (a CNN) and **DeiT-Tiny** (a Vision Transformer), both fine-tuned on
**CIFAR-10**, and ask two questions:

1. **Method:** is it better to choose what to keep from the weights alone (the **weights-only
   baseline**, truncated SVD) or from the layer's outputs on real images (the **data-aware approach**,
   activation PCA)?
2. **Architecture:** which of the two models is easier to compress?

## How it works

Each target layer `y = Wx + b`, with `W` of size `m × n`, is replaced by two thin layers
`y ≈ A(Bx) + b'`, with `A` of size `m × k` and `B` of size `k × n`. This costs `k(m+n)` weights instead of `mn`.

| | Weights-only baseline: weight SVD | Data-aware approach: activation PCA |
| --- | --- | --- |
| Directions come from | `W` itself (no data) | the covariance of the layer's outputs on 500 training images |
| Factors | `A = U_k Σ_k`, `B = V_kᵀ` | `A = U_k`, `B = U_kᵀ W` |
| Bias | unchanged | the mean output is folded in |

- **Layers compressed:** all 20 convolutions in ResNet-18 (each becomes a convolution with `k` filters
  followed by a 1×1 convolution), and the 48 linear layers inside DeiT-Tiny's 12 blocks.
- **Ranks:** `k = ⌊keep · mn / (m+n)⌋` for `keep` = 25, 50, 75%. A second rule keeps 90, 95 or 99% of
  each layer's variance instead.
- **Training:** ImageNet-pretrained weights, images resized to 128×128, 2 epochs of AdamW with a one-cycle
  schedule (peak learning rate 5e-4 for ResNet-18, 1e-4 for DeiT-Tiny; chosen by convention, not tuned).
  Recovery uses 1 epoch at one fifth of that rate.

## Running it

Run these from the project folder.

```bash
conda env create -p ./env -f environment.yml
```

```bash
HF_HOME=./hf_cache ./env/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('uoft-cs/cifar10', repo_type='dataset', local_dir='data/cifar10_hf')"
```

The scripts skip work whose results already exist, so to reproduce from scratch, move the included
results aside first:

```bash
mv results results_reference
```

```bash
bash run_all.sh
```

Everything runs on the CPU and takes several hours. Set `PROJECT_ROOT` to keep data, checkpoints and
results in another folder.

| File | What it does |
| --- | --- |
| `common.py` | Data, models, training loop, accuracy and size |
| `compress.py` | Weight SVD, activation PCA, and rebuilding a layer as two |
| `1_finetune_baselines.py` | Trains the two uncompressed baselines |
| `2_spectra.py` | Spectra of weights and outputs |
| `3_sweep.py` | Compresses both models with both methods at every size |
| `4_recovery.py` | One epoch of fine-tuning for each compressed model |
| `5_sensitivity.py` | Compresses one layer at a time |
| `iterative_compress.py` | Extra experiment: compress DeiT-Tiny gradually, retraining between cuts |
| `one_step_compress.py` | Its comparison: one cut to the same size, with the same training |
| `control_extra_epoch.py` | Control: one extra epoch on the uncompressed models |
| `results/`, `logs/` | Numbers, figures and run logs |

The last three scripts are not part of `run_all.sh`. After step 1, run them with `./env/bin/python <script>`.

## Findings

### Baselines

| | ResNet-18 | DeiT-Tiny |
| --- | --- | --- |
| Test accuracy | 94.5% | 95.3% |
| Parameters | 11.18 M | 5.50 M |
| File size | 44.8 MB | 22.1 MB |

### Outputs are far more low-rank than weights

![Share of directions needed by depth](results/exp1_rank90_by_depth.png)

Holding 90% of the weight energy takes about 60% of the directions (0.59 ResNet-18, 0.64 DeiT-Tiny).
Holding 90% of the output variance takes only 0.27 and 0.37. The weights use many directions, but real
images exercise far fewer. ResNet-18's last convolution needs just 3%.

### The data-aware approach beats the weights-only baseline

![Accuracy against parameters kept](results/exp2_accuracy_vs_params.png)

Test accuracy (%) with all target layers compressed and no retraining:

| Model, method | 25% | 50% | 75% |
| --- | --- | --- | --- |
| ResNet-18, SVD | 12.6 | 43.2 | 90.8 |
| ResNet-18, PCA | 42.5 | 91.3 | 93.8 |
| DeiT-Tiny, SVD | 10.1 | 9.9 | 35.5 |
| DeiT-Tiny, PCA | 46.8 | 85.0 | 92.0 |

PCA wins at every size. SVD drops DeiT-Tiny to chance level (10%) at 25% and 50%. ResNet-18 holds up
better than DeiT-Tiny at 50% and 75%, though not at 25%. With the variance rule, ResNet-18 with PCA
reaches 87.0% using 35% of its parameters; the same rule does not help DeiT-Tiny.

Part of PCA's lead may come from its bias correction, which SVD does not get. We did not separate the two.

### One epoch of fine-tuning repairs much of the damage

![Accuracy before and after fine-tuning](results/exp3_recovery.png)

| Model, method | 25% | 50% | 75% |
| --- | --- | --- | --- |
| ResNet-18, SVD | 12.6 → 88.9 | 43.2 → 93.7 | 90.8 → 94.5 |
| ResNet-18, PCA | 42.5 → 90.4 | 91.3 → 94.0 | 93.8 → 94.7 |
| DeiT-Tiny, SVD | 10.1 → 52.3 | 9.9 → 80.1 | 35.5 → 90.7 |
| DeiT-Tiny, PCA | 46.8 → 80.8 | 85.0 → 91.0 | 92.0 → 94.0 |

ResNet-18 recovers almost fully and the two methods end close together. DeiT-Tiny recovers only partly,
and PCA's better starting point still matters.

A control run gave each uncompressed model the same extra epoch (on separately retrained baselines):
ResNet-18 gained 0.35 points and DeiT-Tiny 0.26. Gains of this size should not be credited to recovery,
but most of the recovery above is far larger.

### Where the redundancy sits

Compressing one layer at a time ([ResNet-18](results/exp4_sensitivity_resnet18.png),
[DeiT-Tiny](results/exp4_sensitivity_deit_tiny.png), measured on 2,000 test images, noise about ±0.5):

- **ResNet-18** is fragile early and very redundant late. The first convolution loses 44 points under SVD
  at 25%, while the last stage, with 75% of the convolution weights, loses under 1 point.
- **DeiT-Tiny** spreads its sensitivity evenly; no single layer loses more than about 6 points.
- **Losses compound.** With PCA at 25%, the single-layer losses add to 16 points for ResNet-18, but
  compressing every layer together loses 52.

### Gradual compression did not beat a single cut

Since retraining repairs much of the damage, we tried compressing DeiT-Tiny in steps: a data-aware cut,
2 epochs of fine-tuning, new PCA statistics from the fine-tuned model, then a deeper cut. The goal was the
smallest model that stays at 90% accuracy. We then compared it with one cut straight to the same size,
given the same 4 epochs and learning-rate schedule.

| DeiT-Tiny | Parameters kept | Right after the cut | After fine-tuning |
| --- | --- | --- | --- |
| Gradual, round 1 | 51% | 84.4% | 92.1% (2 epochs) |
| Gradual, round 2 | 37% | 84.0% | 89.2% (4 epochs in total) |
| One cut | 37% | 68.1% | 89.7% (4 epochs) |

Each gradual cut did far less damage, but with equal training the two approaches ended about equal.
The smallest model that stayed at or above 90% was round 1, with half the parameters; at 37% both fell just short.

This used baselines retrained on a second machine (DeiT-Tiny: 94.9%), so compare these numbers with each
other, not with the tables above. Each variant was run once, and the stop rule used the test set.

### Conclusion

Choosing directions from the data is clearly better than choosing them from the weights. In this setup
ResNet-18 is more compressible than DeiT-Tiny, largely because its spare capacity sits in the layers that
hold most of its weights. This is a result about these two models, not about CNNs and transformers in general.

## Limitations

- One run with one random seed.
- Images at 128×128 instead of the models' native 224×224.
- Short training: 2 epochs for the baselines and 1 for recovery.
- PCA statistics for every layer come from the uncompressed model, so they ignore how earlier cuts
  change later inputs.
- Learning rates were not tuned, and no separate validation set was used.
