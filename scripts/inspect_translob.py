"""Print the TransLOB structure (layers, tensor shapes, parameter counts) and check it against the paper
(Wallbridge 2020, arXiv:2003.00130, S3 and Table 2).   python scripts/inspect_translob.py"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.translob import CausalConv1d, TransLOB  # noqa: E402

T, L = 100, 10
model = TransLOB(levels=L, history=T).eval()
x = torch.randn(2, 1, T, 4 * L)


def n(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- structure
print("=" * 78, "\nModule tree\n" + "=" * 78)
print(model)

print("\n" + "=" * 78, "\nForward pass, batch of 2 windows (B, 1, T=100, 40)\n" + "=" * 78)
shapes = []
hooks = [m.register_forward_hook(lambda m, i, o, name=name: shapes.append((name, tuple(i[0].shape), tuple(
    (o[0] if isinstance(o, tuple) else o).shape), type(m).__name__)))
         for name, m in model.named_modules() if name and not list(m.children())]
model(x)
for h in hooks:
    h.remove()
print(f"{'layer':32s} {'type':14s} {'input':18s} -> output")
for name, i, o, t in shapes:
    print(f"{name:32s} {t:14s} {str(i):18s} -> {o}")
print("(block.* appears twice: the same transformer block is applied in both iterations)")

print("\n" + "=" * 78, "\nParameters\n" + "=" * 78)
for part, m in [("dilated causal convs", model.convs), ("layer norm", model.norm),
                ("transformer block (shared)", model.block), ("dense 64", model.hidden), ("output layer", model.fc)]:
    print(f"{part:28s} {n(m):>8,}")
print(f"{'total':28s} {n(model):>8,}")

# ---------------------------------------------------------------- checks against the paper
convs = [m for m in model.convs if isinstance(m, CausalConv1d)]
attn = model.block.attn
feats = model.features(x)
y = x.clone()
y[:, :, 60:] += torch.randn_like(y[:, :, 60:])
causal = torch.allclose(model.features(y)[:, :60], feats[:, :60], atol=1e-5)
receptive = 1 + sum((c.kernel_size[0] - 1) * c.dilation[0] for c in convs)

checks = [
    ("S3  input is the last 100 events x 40 LOB columns", tuple(x.shape[2:]) == (100, 40)),
    ("S3  five 1-D dilated causal conv layers", len(convs) == 5),
    ("S3  14 features per conv layer", all(c.out_channels == 14 for c in convs)),
    ("S3  kernel size 2", all(c.kernel_size == (2,) for c in convs)),
    ("S3  dilation rates 1, 2, 4, 8, 16", [c.dilation[0] for c in convs] == [1, 2, 4, 8, 16]),
    ("S3  first filter spans all 40 columns", convs[0].in_channels == 40),
    ("S3  ReLU after every conv", sum(isinstance(m, nn.ReLU) for m in model.convs) == 5),
    ("S3  conv output is (100, 14)", tuple(model.convs(x.squeeze(1).transpose(1, 2)).shape[1:]) == (14, 100)),
    ("S3  layer normalisation after the convs", isinstance(model.norm, nn.LayerNorm)),
    ("S3  + 1-D temporal encoding -> (N=100, d=15)", tuple(feats.shape[1:]) == (100, 15)),
    ("T2  3 attention heads, each of size d/C = 5", attn.heads == 3 and attn.dh == 5),
    ("S3  attention scaled by 1/sqrt(d), d = 15", abs(attn.scale - 15 ** -0.5) < 1e-9),
    ("S3  masked attention: entities only see their causal past", causal),
    ("S3  W_O is d x d", tuple(attn.out.weight.shape) == (15, 15)),
    ("S3  feedforward inner size 4d = 60, ReLU", model.block.mlp[0].out_features == 60
     and isinstance(model.block.mlp[1], nn.ReLU)),
    ("S3  post-norm: LN(MHA(X)+X), then LN(MLP(Z)+Z)", isinstance(model.block.norm1, nn.LayerNorm)
     and isinstance(model.block.norm2, nn.LayerNorm)),
    ("S3  no dropout inside the transformer block",
     not any(isinstance(m, nn.Dropout) for m in model.block.modules())),
    ("T2  2 transformer iterations, weights shared", model.iterations == 2),
    ("S3  flatten -> dense 64 with ReLU", model.hidden.in_features == 100 * 15 and model.hidden.out_features == 64),
    ("S3  L2 regularisation on the dense layer", float(model.regularization().detach()) > 0),
    ("T2  dropout 0.1 before the output layer", model.dropout.p == 0.1),
    ("S3  3 output classes (softmax inside the loss)", model.fc.out_features == 3),
]
print("\n" + "=" * 78, "\nChecks against the paper (S3 = paper section 3, T2 = Table 2)\n" + "=" * 78)
for text, ok in checks:
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
print(f"\n  info: conv receptive field = {receptive} events (1 + 1+2+4+8+16)")
print("  info: training settings (Adam, lr 1e-4, batch 32) are set in scripts/train_translob.py")
print("  not in the paper, chosen here: position encoding = linspace(-1, 1, 100); L2 strength 0.01")
failed = sum(not ok for _, ok in checks)
print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
sys.exit(1 if failed else 0)
