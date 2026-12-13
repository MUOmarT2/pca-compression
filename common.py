"""
Shared helpers used by every experiment script:
loading CIFAR-10, building the two models, training, and measuring accuracy.
"""
import io
import json
import os

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------- settings ---
ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
RESULTS_DIR = os.path.join(ROOT, "results")
for d in (CKPT_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

IMG_SIZE = 128          # CIFAR images are 32x32; we upscale to 128 (224 is too slow on CPU)
BATCH_SIZE = 64
N_CALIB = 500           # images used by activation PCA (from the TRAINING set)
N_SENS = 2000           # test images used by the layer-sensitivity experiment

# The two models, as named in the timm library
MODEL_NAMES = {
    "resnet18": "resnet18.tv_in1k",               # CNN, ~11M parameters
    "deit_tiny": "deit_tiny_patch16_224.fb_in1k",  # ViT, ~5.5M parameters
}

# Fine-tuning learning rates (transformers usually need a smaller one)
BASE_LR = {"resnet18": 5e-4, "deit_tiny": 1e-4}

# Both models were pretrained with the standard ImageNet colour normalisation
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

torch.set_num_threads(os.cpu_count())
torch.manual_seed(0)


# -------------------------------------------------------------------- data ---
def load_cifar10(split):
    """Return (images, labels): images is a uint8 tensor of shape (N, 3, 32, 32)."""
    cache = os.path.join(DATA_DIR, f"cifar10_{split}.npz")
    if not os.path.exists(cache):
        # First run: decode the PNG images from the Hugging Face parquet file once
        df = pd.read_parquet(os.path.join(DATA_DIR, "cifar10_hf", "plain_text",
                                          f"{split}-00000-of-00001.parquet"))
        imgs = np.stack([np.array(Image.open(io.BytesIO(r["bytes"])).convert("RGB"))
                         for r in df["img"]])
        np.savez_compressed(cache, x=imgs, y=df["label"].to_numpy())
    d = np.load(cache)
    x = torch.from_numpy(d["x"]).permute(0, 3, 1, 2).contiguous()  # (N, H, W, 3) -> (N, 3, H, W)
    y = torch.from_numpy(d["y"]).long()
    # Shuffle once with a fixed seed so that "the first 2000 test images" is a random sample
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    x, y = x[perm], y[perm]
    if os.environ.get("SMOKE_TEST"):  # tiny subset, only used to check the scripts run end to end
        x, y = x[:300], y[:300]
    return x, y


def preprocess(x_uint8, train=False):
    """uint8 images -> normalised float tensor at IMG_SIZE, ready for the model."""
    x = x_uint8.float() / 255.0
    if train:  # light augmentation: random horizontal flip
        flip = torch.rand(len(x)) < 0.5
        x[flip] = x[flip].flip(-1)
    x = F.interpolate(x, size=IMG_SIZE, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


# ------------------------------------------------------------------ models ---
def create_model(name, pretrained=True):
    """ImageNet-pretrained model with a new 10-class head for CIFAR-10."""
    extra = {"img_size": IMG_SIZE} if name == "deit_tiny" else {}  # ViT needs to know the image size
    return timm.create_model(MODEL_NAMES[name], pretrained=pretrained, num_classes=10, **extra)


def load_baseline(name):
    """The fine-tuned (uncompressed) model saved by 1_finetune_baselines.py."""
    model = create_model(name, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"{name}_baseline.pt")))
    return model.eval()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def file_size_mb(model):
    """Size of the saved weights in megabytes (float32 = 4 bytes per parameter)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


# ------------------------------------------------------ train and evaluate ---
@torch.no_grad()
def evaluate(model, x, y, n=None):
    """Top-1 accuracy (0..1) on the first n images (all of them if n is None)."""
    model.eval()
    if n is not None:
        x, y = x[:n], y[:n]
    correct = 0
    for i in range(0, len(x), 250):
        logits = model(preprocess(x[i:i + 250]))
        correct += (logits.argmax(1) == y[i:i + 250]).sum().item()
    return correct / len(x)


def train(model, x, y, epochs, lr, tag=""):
    """Plain fine-tuning loop: AdamW + a one-cycle learning-rate schedule."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps_per_epoch = len(x) // BATCH_SIZE
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, pct_start=0.1,
                                                total_steps=epochs * steps_per_epoch)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x))
        running = 0.0
        for step in range(steps_per_epoch):
            idx = order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
            loss = F.cross_entropy(model(preprocess(x[idx], train=True)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
            if (step + 1) % 100 == 0:
                print(f"{tag} epoch {epoch + 1} step {step + 1}/{steps_per_epoch} "
                      f"loss {running / 100:.3f}", flush=True)
                running = 0.0
    return model.eval()


def save_json(obj, filename):
    with open(os.path.join(RESULTS_DIR, filename), "w") as f:
        json.dump(obj, f, indent=2)


def load_json(filename):
    with open(os.path.join(RESULTS_DIR, filename)) as f:
        return json.load(f)
