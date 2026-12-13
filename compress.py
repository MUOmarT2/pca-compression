"""
The low-rank compression itself: weight SVD and activation PCA.

Both methods replace one layer W (m x n) with two thin layers A (m x k) and B (k x n),
so the layer computes  y = A (B x) + bias  with k*(m+n) weights instead of m*n.
They only differ in HOW they pick the k directions.
"""
import copy

import torch
import torch.nn as nn


# ------------------------------------------------------------ which layers ---
def target_layers(model, name):
    """List of (layer_name, layer) that gets compressed."""
    if name == "resnet18":
        # every convolution layer (the final classifier is left alone)
        return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    # DeiT-Tiny: qkv, attention proj, mlp.fc1, mlp.fc2 inside every transformer block
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and n.startswith("blocks.")]


def weight_matrix(layer):
    """The layer's weight as a 2D matrix of shape (m, n) = (outputs, inputs).
    A conv weight (out, in, kh, kw) is flattened to (out, in*kh*kw): each row is one filter."""
    w = layer.weight.detach()
    return w.reshape(w.shape[0], -1)


def layer_bias(layer):
    m = layer.weight.shape[0]
    return layer.bias.detach() if layer.bias is not None else torch.zeros(m)


# ------------------------------------------------------------- rank maths ---
def rank_for_retention(m, n, keep):
    """k such that k*(m+n) = keep * m*n   (keep = 0.25, 0.50 or 0.75)."""
    return max(1, int(keep * m * n / (m + n)))


def rank_for_variance(values, frac):
    """Smallest k whose top-k values hold `frac` of the total
    (values = singular values squared, or PCA eigenvalues)."""
    cum = torch.cumsum(values, 0) / values.sum()
    return int((cum < frac).sum().item()) + 1


def saves_params(m, n, k):
    """Factorising only saves space below the break-even rank m*n/(m+n)."""
    return k * (m + n) < m * n


# ------------------------------------------------------- the two methods ---
def svd_factors(layer, k):
    """Weight SVD: keep the top-k singular directions of W. Needs no data."""
    W = weight_matrix(layer).double()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)  # W = U diag(S) Vh
    A = U[:, :k] * S[:k]          # (m, k): output directions scaled by importance
    B = Vh[:k]                     # (k, n): input directions
    return A, B, layer_bias(layer).double()


def pca_factors(layer, k, stats):
    """Activation PCA: keep the top-k directions of the layer's OUTPUTS on real images.
    y_hat = mean + Uk Uk^T (y - mean), and with y = W x + b this becomes
    y_hat = Uk (Uk^T W) x + [mean + Uk Uk^T (b - mean)]   <- the mean is folded into the bias."""
    mean, cov = stats["mean"], stats["cov"]
    eigvals, eigvecs = torch.linalg.eigh(cov)      # ascending order
    Uk = eigvecs[:, eigvals.argsort(descending=True)[:k]]  # (m, k) top-k output directions
    W = weight_matrix(layer).double()
    b = layer_bias(layer).double()
    A = Uk                                          # (m, k)
    B = Uk.T @ W                                    # (k, n)
    new_bias = mean + Uk @ (Uk.T @ (b - mean))
    return A, B, new_bias


# ------------------------------------------- rebuild one layer as two layers ---
def build_two_layers(layer, A, B, bias):
    """Turn factors A (m x k), B (k x n) into two real layers that replace `layer`."""
    k = B.shape[0]
    if isinstance(layer, nn.Conv2d):
        out_ch, in_ch, kh, kw = layer.weight.shape
        # B = a normal conv with the original kernel size, but only k output channels
        first = nn.Conv2d(in_ch, k, (kh, kw), stride=layer.stride, padding=layer.padding,
                          dilation=layer.dilation, bias=False)
        first.weight.data = B.reshape(k, in_ch, kh, kw).float()
        # A = a 1x1 conv that maps the k channels back up to the original out channels
        second = nn.Conv2d(k, out_ch, 1, bias=True)
        second.weight.data = A.reshape(out_ch, k, 1, 1).float()
    else:
        m, n = A.shape[0], B.shape[1]
        first = nn.Linear(n, k, bias=False)
        first.weight.data = B.float()
        second = nn.Linear(k, m, bias=True)
        second.weight.data = A.float()
    second.bias.data = bias.float()
    return nn.Sequential(first, second)


def compress_layer(model, layer_name, method, k, stats=None):
    """Replace one named layer of `model` (in place) by its rank-k factorisation."""
    layer = model.get_submodule(layer_name)
    if method == "svd":
        A, B, bias = svd_factors(layer, k)
    else:
        A, B, bias = pca_factors(layer, k, stats[layer_name])
    model.set_submodule(layer_name, build_two_layers(layer, A, B, bias))


def compress_model(model, name, method, keep=None, var_frac=None, stats=None):
    """Return a compressed COPY of the model.
    keep     -> same share of parameters kept in every layer (25/50/75%)
    var_frac -> each layer gets the rank that keeps this share of variance (optional extension)"""
    model = copy.deepcopy(model)
    ranks = {}
    for lname, layer in target_layers(model, name):
        m, n = weight_matrix(layer).shape
        if keep is not None:
            k = rank_for_retention(m, n, keep)
        else:
            k = rank_for_variance(variance_spectrum(layer, method, stats and stats.get(lname)), var_frac)
        if not saves_params(m, n, k):
            continue  # factorising would make this layer bigger, so leave it intact
        compress_layer(model, lname, method, k, stats)
        ranks[lname] = k
    return model.eval(), ranks


def variance_spectrum(layer, method, layer_stats=None):
    """Sorted 'importance' values: squared singular values (SVD) or output eigenvalues (PCA)."""
    if method == "svd":
        return torch.linalg.svdvals(weight_matrix(layer).double()) ** 2
    return torch.linalg.eigvalsh(layer_stats["cov"]).flip(0).clamp(min=0)


# ------------------------------------------ statistics for activation PCA ---
@torch.no_grad()
def collect_output_stats(model, layer_names, images, preprocess):
    """Run images through the ORIGINAL model and record, for every layer, the mean and
    covariance of its outputs. Every spatial position (CNN) or token (ViT) is one sample."""
    sums, outer, counts, hooks = {}, {}, {}, []

    def make_hook(lname):
        def hook(_module, _inp, out):
            if out.dim() == 4:   # conv output (N, C, H, W) -> one row per position: (N*H*W, C)
                out = out.permute(0, 2, 3, 1).reshape(-1, out.shape[1])
            else:                # linear output (N, tokens, C) -> one row per token
                out = out.reshape(-1, out.shape[-1])
            out = out.double()
            sums[lname] = sums.get(lname, 0) + out.sum(0)
            outer[lname] = outer.get(lname, 0) + out.T @ out
            counts[lname] = counts.get(lname, 0) + out.shape[0]
        return hook

    for lname in layer_names:
        hooks.append(model.get_submodule(lname).register_forward_hook(make_hook(lname)))
    model.eval()
    for i in range(0, len(images), 50):
        model(preprocess(images[i:i + 50]))
    for h in hooks:
        h.remove()

    stats = {}
    for lname in layer_names:
        mean = sums[lname] / counts[lname]
        cov = outer[lname] / counts[lname] - torch.outer(mean, mean)
        stats[lname] = {"mean": mean, "cov": cov, "n_samples": counts[lname]}
    return stats
